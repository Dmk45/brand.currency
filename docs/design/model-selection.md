# Model Selection

## Status: decided — TFT + modified MoE

**Decision (December 2026):** the model is a **Temporal Fusion Transformer (TFT)** with a custom modified mixture-of-experts mechanism — parameter-level engagement gating on dense layers and a 3-set attention bank, trained as a single model across all horizons. Full spec: [Architecture: TFT + Modified MoE](architecture-tft-moe.md). Implementation: `src/brand_currency_data/models/`.

The analysis below is retained as the decision record — it documents why TFT/quantile forecasting was chosen over the alternatives (the exceedance-probability target maps to prediction type 5, where transformers have the clearest advantage).

## Prediction types and model trade-offs

The table below summarises the performance trade-offs across candidate prediction types. "Typical model size" refers to parameter counts for neural approaches; tree-based models scale differently.

| # | Prediction Type | Real-World Accuracy & Generalization | Performance (Speed & Compute) | Best Model Types | Typical Model Size |
| --- | --- | --- | --- | --- | --- |
| 1 | **Next-Bar (Single-Step)** | Moderate–High relative to multi-step. Low error accumulation, though single-bar noise can cause false signals. | Fast. Minimal output layer (1 value); fast inference for live trading. | GRU, LSTM, 1D-CNN, Gradient Boosted Trees (XGBoost/LightGBM) | Small–Medium (~50K–500K params for RNNs) |
| 2 | **Multi-Step (Direct / Recursive)** | Low–Moderate. Accuracy degrades rapidly after t+2 as market noise compounds over consecutive bars. | Moderate–Slow. Recursive loops add latency; direct multi-output requires larger final layers. | Seq2Seq (Encoder-Decoder), PatchTST, N-BEATS, Temporal Fusion Transformer | Medium–Large (~500K–5M+ params) |
| 3 | **Aggregated Window** | High. Smoothing over a future window filters single-candle noise, improving out-of-sample stability. | Fast. Same single-scalar output efficiency as next-bar prediction. | LSTM, GRU, TCN, LightGBM | Small–Medium (~50K–500K params) |
| 4 | **Classification (Directional)** | Moderate–High. Easier for models to learn regime/direction boundaries than exact continuous prices. | Fast. Outputs class logits (e.g. 3 classes); ideal for rapid trade execution. | LSTM/GRU + Attention, TabNet, CatBoost / XGBoost | Small–Medium (~50K–1M params) |
| 5 | **Triple-Barrier Method** | Moderate–High. Labels each observation by which barrier — upper profit-take, lower stop-loss, or vertical time limit — is touched first, producing 3-class targets that capture volatility regimes and trade viability rather than raw direction. Well suited to meta-labelling and position-sizing decisions. Accuracy depends heavily on barrier calibration; barriers set too tight or too loose collapse the classes. | Fast at inference (3-class logits). Training cost similar to classification; barrier labelling is a cheap preprocessing step, though it requires lookahead within each sample's horizon. | LSTM/GRU + Attention, gradient-boosted trees (XGBoost/LightGBM/CatBoost), TabNet; often paired with a second-stage meta-model that filters primary signals | Small–Medium (~50K–1M params); ensemble/meta-label setups up to ~2M params |
| 6 | **Probabilistic (Quantiles)** | High calibration. Instead of one exact price, reliably captures volatility ranges and tail risk. | Moderate. Requires Pinball Loss across multiple quantile heads (e.g. P10, P50, P90). | DeepAR, Temporal Fusion Transformer (TFT), Quantile LSTM | Medium–Large (~300K–3M params) |
| 7 | **Time-to-Event (Survival)** | Moderate. Works well for volatility/breakout timing, but struggles during sudden structural market shifts. | Moderate. Custom survival losses (Cox/Weibull) require careful batching. | DeepSurv, Weibull Time-to-Event RNN (WTTE-RNN) | Small–Medium (~100K–500K params) |

## Candidate model families

### Recurrent networks (LSTM / GRU)

- **Pros:** Small, fast to train, well-suited to short sequential windows; the current implementation is a two-branch `CurrencyLSTM`. GRU is a cheaper alternative with similar behaviour on short sequences.
- **Cons:** Sequential processing limits parallelism; struggles with very long-range dependencies; harder to scale to large feature sets.
- **Fit:** Strong candidate for next-bar and aggregated-window prediction on short windows (the current `<3 months` training-data regime).

### Transformers / attention models (PatchTST, TFT, N-BEATS-style)

- **Pros:** Capture long-range dependencies and cross-feature interactions; PatchTST and TFT are designed for multivariate time series; often better generalisation when sufficient data exists.
- **Cons:** Larger, more compute-hungry, need more data to outperform simpler models; higher risk of overfitting on small datasets.
- **Fit:** Worth testing if the dataset grows or if the aggregated-window/probabilistic targets are chosen; likely overkill for the current small-data regime but is the main "upgrade" path.

### Gradient-boosted trees (XGBoost / LightGBM / CatBoost)

- **Pros:** Excellent on tabular features, fast to train on CPU, strong baselines for classification and regression on engineered features (lags, rolling statistics).
- **Cons:** Require manual feature engineering for temporal structure; weaker at raw long-sequence modelling.
- **Fit:** Should be included as a baseline/control in every experiment regardless of the neural model chosen.

### Statistical / naive baselines

- Persistence (last observed value), moving averages, ARIMA-class models.
- **Mandatory controls.** Any neural model must beat these before it is considered useful. The current training script already reports a persistence baseline (`persistence_baseline_mae`, `mae_skill_vs_persistence` in the training report).

## Decision framework (historical — decision made)

Model selection proceeded in this order:

1. **Fix the prediction target first.** Market (currency / stock / futures), instrument, output type (one of the six above), and horizon must be decided before comparing architectures. See the "Choose the market and prediction target" section of the README.
2. **Build the dataset and baselines.** Produce a reproducible dataset with leakage-safe chronological splits.
3. **Run a small controlled bake-off.** Train 2–3 candidate architectures on identical windows and splits; keep the existing LSTM and simple baselines as controls.
4. **Compare on out-of-sample metrics** (see [Evaluation](evaluation.md)) — not training loss. Prefer the simplest model that beats baselines consistently across regimes.
5. **Record the decision.** Version the chosen architecture, config, and evaluation evidence. **Done — see the status note above.**

Practical bias applied: given limited compute (see [Hardware & CUDA](hardware-cuda.md)) and the probabilistic multi-horizon target, TFT was selected over the smaller LSTM baseline — the quantile/distributional output plays to transformer strengths, and the MoE mechanism preserves a fixed parameter budget.
