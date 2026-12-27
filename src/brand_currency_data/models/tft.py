"""Temporal Fusion Transformer with optional modified-MoE components.

Faithful-but-compact TFT (arXiv:1912.09363):

- Variable Selection Networks (VSN) for past / future / static covariates
- Gated Residual Networks (GRN) as the core block
- LSTM encoder-decoder for local sequence processing
- Interpretable-style multi-head self-attention (standard MHA backbone;
  optionally replaced by the modified-MoE attention bank)
- Quantile output head trained with pinball loss

When ``use_moe=True``:
  * the attention module becomes ``AttentionExpertBank`` (3 attention sets,
    router picks one);
  * GRN dense layers become ``MoEDense`` gated by the parameter-level
    engagement distribution (dense layers only, per the current experiment).

``timeframe_ids`` (optional, shape (B,)) conditions the MoE routers so
parameters can specialise per horizon; experts emerge from the engagement
distribution rather than being predefined.
"""

from __future__ import annotations

import torch
from torch import nn

from .moe import AttentionExpertBank, MoEDense


class GatedResidualNetwork(nn.Module):
    """GRN: LayerNorm(a + GLU(W1 @ ELU(W2 a + W3 c + b2) + b1))."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int | None = None,
        d_context: int | None = None,
        dropout: float = 0.1,
        moe_context_size: int | None = None,
        routing: str = "learned",
        moe_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        d_hidden = d_hidden or d_model * 4
        d_context = d_context or 0
        self.d_context = d_context
        self.use_moe = moe_context_size is not None
        in_dim = d_model + d_context
        fc2_cls = (
            (lambda i, o: MoEDense(i, o, moe_context_size, routing=routing, threshold=moe_threshold))
            if self.use_moe
            else nn.Linear
        )
        self.fc2 = fc2_cls(in_dim, d_hidden)
        self.fc1 = nn.Linear(d_hidden, d_model * 2)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, a: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if context is None or self.d_context == 0:
            context = torch.zeros(a.shape[0], a.shape[1] if a.dim() > 2 else 1, 0, device=a.device, dtype=a.dtype)
        if self.d_context == 0:
            inp = a
        else:
            inp = torch.cat([a, context], dim=-1)
        if self.use_moe:
            # Router context must be per-sample (B, context_size): pool over
            # time. Prefer the GRN context vector; fall back to `a`.
            src = context if context.shape[-1] > 0 else a
            moe_ctx = src.mean(dim=1) if src.dim() == 3 else src
            eta2 = torch.nn.functional.elu(self.fc2(inp, moe_ctx))
        else:
            eta2 = torch.nn.functional.elu(self.fc2(inp))
        eta1 = self.fc1(self.dropout(eta2))
        value, gate = eta1.chunk(2, dim=-1)
        gated = value * torch.sigmoid(gate)
        return self.norm(a + self.dropout(gated))


class VariableSelectionNetwork(nn.Module):
    """Instance-wise variable selection over univariate covariates.

    Each variable column is embedded to d_model; a GRN scores the flattened
    embeddings and softmax weights combine them.
    """

    def __init__(self, n_vars: int, d_model: int, d_hidden: int | None = None, dropout: float = 0.1, **grn_kwargs) -> None:
        super().__init__()
        self.n_vars = n_vars
        self.embeddings = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_vars)])
        self.grn = GatedResidualNetwork(n_vars * d_model, d_hidden, dropout=dropout, **grn_kwargs)
        self.weight_proj = nn.Linear(n_vars * d_model, n_vars)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, n_vars) -> list of (B, T, d_model)
        embeds = [emb(x[..., i : i + 1]) for i, emb in enumerate(self.embeddings)]
        stacked = torch.stack(embeds, dim=-1)  # (B, T, d_model, n_vars)
        flat = stacked.reshape(*x.shape[:2], -1)  # (B, T, d_model*n_vars)
        # GRN expects (B, T, d); flatten batch*time for the GRN then restore
        b, t, _ = flat.shape
        scores = self.weight_proj(self.grn(flat.reshape(b * t, -1)).reshape(b, t, -1))
        weights = torch.softmax(scores, dim=-1)  # (B, T, n_vars)
        # weighted sum over variables: (B,T,d,n) x (B,T,1,n) -> (B,T,d)
        out = (stacked * weights.unsqueeze(2)).sum(dim=-1)
        return out


class TFTModel(nn.Module):
    """Temporal Fusion Transformer producing quantile forecasts.

    Args:
        n_past_vars: number of historical covariate columns
        n_future_vars: number of known-future covariate columns (may be 0)
        n_static_vars: number of static covariates (may be 0)
        n_quantiles: number of quantile outputs per future step
        d_model: model width
        n_heads: attention heads per set
        n_attention_sets: MoE attention bank size (3 per design)
        n_horizons: timeframe ids for MoE conditioning (0 disables)
        use_moe: enable modified-MoE attention bank + MoEDense gating
        routing: "learned" | "magnitude" | "none" (none disables param gating)
        moe_threshold: engagement threshold x for parameter gating
    """

    def __init__(
        self,
        n_past_vars: int,
        n_future_vars: int = 0,
        n_static_vars: int = 0,
        n_quantiles: int = 3,
        d_model: int = 32,
        n_heads: int = 4,
        lstm_layers: int = 1,
        dropout: float = 0.1,
        n_attention_sets: int = 3,
        n_horizons: int = 0,
        use_moe: bool = False,
        routing: str = "learned",
        moe_threshold: float = 0.5,
        moe_rank: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_moe = use_moe
        self.n_horizons = n_horizons
        # Router context size: timeframe embedding when horizons are defined,
        # else the static-encoder width, else d_model (learned shared ctx).
        moe_ctx = d_model if use_moe else None

        def grn(d_context: int | None = None, **overrides):
            kwargs = dict(d_hidden=d_model * 4, d_context=d_context, dropout=dropout)
            if use_moe:
                kwargs.update(moe_context_size=moe_ctx, routing=routing, moe_threshold=moe_threshold)
            kwargs.update(overrides)
            return GatedResidualNetwork(d_model, **kwargs)

        # VSNs use plain GRNs: variable selection is not part of the MoE
        # expert structure (MoE applies to the sequence-processing blocks).
        self.vsn_past = VariableSelectionNetwork(n_past_vars, d_model, d_hidden=d_model * 4, dropout=dropout)
        self.vsn_future = VariableSelectionNetwork(n_future_vars, d_model, d_hidden=d_model * 4, dropout=dropout) if n_future_vars > 0 else None
        self.vsn_static = VariableSelectionNetwork(n_static_vars, d_model, d_hidden=d_model * 4, dropout=dropout) if n_static_vars > 0 else None

        self.static_context = nn.Linear(d_model, d_model) if n_static_vars > 0 else None
        self.timeframe_embedding = nn.Embedding(max(n_horizons, 1), d_model) if n_horizons > 0 else None

        self.enc_grn = grn(d_context=d_model)
        self.encoder_lstm = nn.LSTM(d_model, d_model, num_layers=lstm_layers, batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.dec_grn = grn(d_context=d_model)
        self.decoder_lstm = nn.LSTM(d_model, d_model, num_layers=lstm_layers, batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0)

        if use_moe:
            self.attention = AttentionExpertBank(d_model, n_heads=n_heads, n_sets=n_attention_sets, dropout=dropout)
        else:
            self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.post_attention_grn = grn()
        self.output = nn.Linear(d_model, n_quantiles)
        self.dropout = nn.Dropout(dropout)

    def _context(self, timeframe_ids: torch.Tensor | None) -> torch.Tensor:
        if self.timeframe_embedding is not None and timeframe_ids is not None:
            return self.timeframe_embedding(timeframe_ids)
        return torch.zeros(1, self.d_model, device=next(self.parameters()).device)

    def forward(
        self,
        past_covariates: torch.Tensor,
        future_covariates: torch.Tensor | None = None,
        static_covariates: torch.Tensor | None = None,
        timeframe_ids: torch.Tensor | None = None,
        n_future_steps: int | None = None,
    ) -> torch.Tensor:
        """Returns quantile forecasts: (B, T_future, n_quantiles).

        ``T_future`` comes from ``future_covariates`` length, or
        ``n_future_steps`` when no future covariates are supplied.
        """
        context = self._context(timeframe_ids)
        if context.shape[0] == 1 and past_covariates.shape[0] != 1:
            context = context.expand(past_covariates.shape[0], -1)
        if self.vsn_static is not None and static_covariates is not None:
            static_emb = self.vsn_static(static_covariates.unsqueeze(1)).squeeze(1)
            if self.static_context is not None:
                static_emb = self.static_context(static_emb)
            context = context + static_emb

        past = self.vsn_past(past_covariates)
        past = self.enc_grn(past, context.unsqueeze(1).expand(-1, past.shape[1], -1))
        _, (h, c) = self.encoder_lstm(past)

        if self.vsn_future is not None and future_covariates is not None:
            future = self.vsn_future(future_covariates)
        else:
            steps = n_future_steps or 1
            future = past[:, -1:, :].expand(-1, steps, -1)
        future = self.dec_grn(future, context.unsqueeze(1).expand(-1, future.shape[1], -1))
        dec_out, _ = self.decoder_lstm(future, (h, c))
        dec_out = self.dropout(dec_out)

        if isinstance(self.attention, AttentionExpertBank):
            attn_out, _ = self.attention(dec_out, dec_out, dec_out, context.unsqueeze(1).expand(-1, dec_out.shape[1], -1))
        else:
            attn_out, _ = self.attention(dec_out, dec_out, dec_out, need_weights=False)
        out = self.post_attention_grn(dec_out + attn_out, context.unsqueeze(1).expand(-1, dec_out.shape[1], -1))
        return self.output(out)


QuantileTFT = TFTModel
