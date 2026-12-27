"""Modified mixture-of-experts components for the TFT architecture.

Design (see docs/design/architecture-tft-moe.md):

- Dense layers are gated by a *parameter-level engagement distribution*:
  the router emits a probability per parameter (via low-rank logits for
  tractability); parameters with probability >= threshold ``x`` engage.
- Attention uses ``n_attention_sets`` fixed attention modules; a router
  selects one set per forward pass. Attention is NOT parameter-gated
  (initial experiment scope).
- Two routing mechanisms are implemented for comparison:
    * ``"learned"``    - a small router network maps context -> logits.
    * ``"magnitude"``  - engagement derived from |weight| statistics.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

RoutingMode = Literal["learned", "magnitude"]


class LearnedParamRouter(nn.Module):
    """Router net: context -> per-parameter engagement probabilities.

    Produces per-parameter logits through a low-rank factorisation
    ``logits = U @ V^T`` where ``U: (out, r)`` and ``V: (in, r)`` are
    produced from the context vector, keeping the parameter count of the
    router small while still yielding a full (out, in) logit matrix.
    """

    def __init__(self, context_size: int, out_features: int, in_features: int, rank: int = 8) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.rank = rank
        self.fc_u = nn.Linear(context_size, out_features * rank)
        self.fc_v = nn.Linear(context_size, in_features * rank)
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def logits(self, context: torch.Tensor) -> torch.Tensor:
        batch = context.shape[0]
        u = self.fc_u(context).view(batch, self.out_features, self.rank)
        v = self.fc_v(context).view(batch, self.in_features, self.rank)
        return torch.einsum("bor,bir->boi", u, v) / (math.sqrt(self.rank) * self.temperature.abs().clamp_min(1e-3))

    def probabilities(self, context: torch.Tensor) -> torch.Tensor:
        logits = self.logits(context)
        return F.softmax(logits.flatten(1), dim=-1).view_as(logits)


class MagnitudeParamRouter(nn.Module):
    """Magnitude-based gating: engagement probability from |weight| stats.

    Experimental baseline for routing mechanism C. Scores each parameter by
    its weight magnitude, squashes through a softmax with a learnable
    inverse temperature, and applies the same threshold rule. Context is
    accepted for interface compatibility but unused.
    """

    def __init__(self, context_size: int, out_features: int, in_features: int, rank: int = 8) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.beta = nn.Parameter(torch.tensor(1.0))
        # registered buffers are filled by the owning MoEDense on first use
        self.register_buffer("weight_ref", torch.zeros(out_features, in_features), persistent=False)

    def set_reference(self, weight: torch.Tensor) -> None:
        with torch.no_grad():
            self.weight_ref.copy_(weight.detach())

    def probabilities(self, context: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        ref = self.weight_ref if weight is None else weight.detach()
        scores = ref.abs().flatten() * self.beta.abs()
        probs = F.softmax(scores, dim=-1)
        batch = context.shape[0] if context is not None else 1
        return probs.view(1, *ref.shape).expand(batch, -1, -1)

    def logits(self, context: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("magnitude router exposes probabilities only")


def build_param_router(
    mode: RoutingMode,
    context_size: int,
    out_features: int,
    in_features: int,
    rank: int = 8,
) -> LearnedParamRouter | MagnitudeParamRouter:
    if mode == "learned":
        return LearnedParamRouter(context_size, out_features, in_features, rank)
    if mode == "magnitude":
        return MagnitudeParamRouter(context_size, out_features, in_features, rank)
    raise ValueError(f"unknown routing mode: {mode}")


class MoEDense(nn.Module):
    """A dense (linear) layer gated by a parameter-level engagement distribution.

    Forward pass:
        probs = router(context)                    # (B, out, in) engagement probs
        engaged = probs >= threshold               # binary mask, or soft weights
        effective_weight = weight * engaged        # only engaged params compute
        output = x @ effective_weight.T + bias

    ``threshold`` (x) is a tunable hyperparameter swept per experiment.
    ``gating="mask"`` zeroes non-engaged parameters; ``gating="weight"``
    scales each parameter by its engagement probability.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        context_size: int,
        routing: RoutingMode = "learned",
        threshold: float = 0.5,
        gating: Literal["mask", "weight"] = "mask",
        rank: int = 8,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.router = build_param_router(routing, context_size, out_features, in_features, rank)
        self.threshold = threshold
        self.gating = gating
        if isinstance(self.router, MagnitudeParamRouter):
            self.router.set_reference(self.linear.weight)

    def _engagement(self, context: torch.Tensor) -> torch.Tensor:
        if isinstance(self.router, MagnitudeParamRouter):
            probs = self.router.probabilities(context, self.linear.weight.detach())
        else:
            probs = self.router.probabilities(context)
        if self.gating == "weight":
            return probs
        return (probs >= self.threshold).to(probs.dtype)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        engagement = self._engagement(context)
        weight = self.linear.weight.unsqueeze(0) * engagement  # (B, out, in)
        batch = weight.shape[0]
        x_flat = x.reshape(batch, -1, x.shape[-1])  # (B, N, in)
        out = torch.einsum("bni,boi->bno", x_flat, weight)
        out = out.reshape(*x.shape[:-1], self.linear.out_features)
        if self.linear.bias is not None:
            out = out + self.linear.bias
        return out


class AttentionExpertBank(nn.Module):
    """Bank of attention parameter sets with a router choosing one.

    ``n_sets`` fixed attention modules; the router emits logits over sets
    and selects the top-1 (hard) or a softmax-weighted combination.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_sets: int = 3,
        dropout: float = 0.1,
        selection: Literal["hard", "soft"] = "hard",
    ) -> None:
        super().__init__()
        self.n_sets = n_sets
        self.selection = selection
        self.attentions = nn.ModuleList(
            [nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True) for _ in range(n_sets)]
        )
        self.router = nn.Linear(d_model, n_sets)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (attention_output, set_probabilities)."""
        logits = self.router(context.mean(dim=1) if context.dim() == 3 else context)
        probs = F.softmax(logits, dim=-1)
        if self.selection == "hard":
            index = probs.argmax(dim=-1)
            outputs = []
            for b in range(query.shape[0]):
                out, _ = self.attentions[int(index[b])](query[b : b + 1], key[b : b + 1], value[b : b + 1], need_weights=False)
                outputs.append(out)
            return torch.cat(outputs, dim=0), probs
        # soft: weight each set's output by its routing probability
        outs = []
        for attn in self.attentions:
            out, _ = attn(query, key, value, need_weights=False)
            outs.append(out)
        stacked = torch.stack(outs, dim=-1)  # (B, T, d, n_sets)
        weighted = (stacked * probs.view(-1, 1, 1, self.n_sets)).sum(dim=-1)
        return weighted, probs
