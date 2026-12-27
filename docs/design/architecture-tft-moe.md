# Model Architecture: TFT + Modified MoE

> **Status:** Decided direction (subject to bake-off validation). Full spec below; implementation in `src/brand_currency_data/models/`.

## Overview

- **Base model:** Temporal Fusion Transformer (TFT) — chosen for quantile forecasting, which directly supports the exceedance-probability output defined in [Prediction Target](prediction-target.md).
- **Modification:** a custom mixture-of-experts (MoE) mechanism inside the transformer, differing from standard MoE in how routing works (see below).
- **Training regime:** ONE model for all timeframes — not three separate models. Experts are not predefined per timeframe; they emerge from the parameter-engagement distribution.

## TFT components (per the original paper, arXiv:1912.09363)

1. **Variable Selection Networks (VSNs)** — separate for static, past (historical) and future (known-future) covariates. Each VSN uses a GRN to produce per-variable weights and embeds each variable to `d_model`, then takes a weighted sum. Gives instance-wise feature selection.
2. **Gated Residual Networks (GRNs)** — the core building block: `GRN(a, c) = LayerNorm(a + GLU(η₁))` where `η₁ = W₁η₂ + b₁`, `η₂ = ELU(W₂a + W₃c + b₂)`. GLU gating lets the model suppress unneeded paths.
3. **Static covariate encoders** — produce context vectors fed into every GRN.
4. **LSTM encoder-decoder** — local sequence processing with VSN+GRN skip connections around each LSTM.
5. **Interpretable multi-head attention** — multi-head self-attention over the decoder outputs with **shared values** and variable-specific queries (this is what makes TFT attention "interpretable").
6. **Quantile output head** — outputs quantiles (e.g. P10/P50/P90); trained with pinball loss. For our target, quantiles → exceedance probabilities via interpolation (see Prediction Target doc).

## The modified MoE

Standard MoE: a router picks/weights a small set of predefined expert networks. Ours differs in three ways:

### 1. Parameter-level engagement distribution (dense layers only — for now)

Instead of routing to a list of experts, the router produces a **probability distribution over individual parameters** of the dense layers. Every parameter whose probability exceeds a threshold **x** is engaged (contributes to computation); the rest are masked out.

- Experts are therefore **emergent, not predefined**: an "expert" is whatever set of parameters the distribution engages for a given input/timeframe.
- During training we condition routing on timeframe so that parameters specialize per horizon — the expectation is that each timeframe's distribution converges to mostly its own params ± borrowed params from other timeframes' regions. This gives per-timeframe specialization inside a single shared model, removing the need to train 3 separate models.
- Attention is **excluded** from parameter-level routing initially — we test dense-layer gating first.

**What "logits" means here:** the router network outputs raw scores (logits) — one per parameter (or per parameter block, via low-rank factorisation for tractability). These are unnormalised; a softmax turns them into the engagement probability distribution. Higher logit → higher engagement probability. Threshold x is applied to the probabilities, not the logits.

### 2. Three attention sets, router chooses one

- There are **3 attention parameter sets** (the TFT interpretable-attention module is replicated 3×).
- The router selects **one** attention set per forward pass (top-1 of its attention logits).
- Each attention set **shares the same large pool of dense layers**, which are gated by the parameter distribution above.

### 3. Threshold x is a tuned hyperparameter

x (minimum engagement probability for a parameter to participate) is swept per experiment — not fixed a priori.

## Planned experiment

- **Modified MoE** (parameter-distribution dense gating + 3 attention sets) vs. **standard 3-expert MoE** baseline (each expert = own attention + own dense layers, router picks one).
- Both trained on identical splits; compared on quantile loss / exceedance-probability metrics per horizon.
- Additionally compare **routing mechanism A vs C**:
  - **A — learned router net:** a small network maps encoder state → per-parameter(-block) logits → softmax → threshold mask.
  - **C — magnitude/gradient-based gating:** engagement derived from parameter statistics (weight magnitude / gradient sensitivity) rather than a learned router.
- Hard metrics from the first training runs decide which mechanism ships.

## Open implementation details

- Parameter-distribution tractability: true per-parameter logits over large dense layers is expensive; plan a low-rank factorisation (logits = u·vᵀ per layer) unless experiments show block-level suffices.
- Whether attention-set selection is hard (top-1) or soft (weighted) during training — start hard per spec, revisit if training is unstable.
- How timeframe conditioning enters the router (horizon id as input vs. separate router heads per horizon).
