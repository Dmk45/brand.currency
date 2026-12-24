# Prediction Target: Multi-Horizon Exceedance Probabilities

> **Status:** Proposed target for the price-prediction model. This defines *what* the model predicts; architecture selection follows in [Model Selection](model-selection.md).

## Target definition

The model outputs a **probability map of whether the future price will exceed specific price levels at specific times**.

Example output:

```
P(price > $80 in 1 week)   = 0.62
P(price > $80 in 1 month)  = 0.50
P(price > $80 in 6 months) = 0.38
```

More generally, for each forecast origin the model produces, for each horizon *h* and each threshold level *L*:

```
P( price(t + h) > L | information available at t )
```

The thresholds *L* are expressed **relative to the current price** (e.g. ±1%, ±5%, ±10% moves from spot at prediction time), and each horizon gets its own probability distribution over outcomes — not a single point forecast.

## Required horizons

| Horizon | Label window | Notes |
| --- | --- | --- |
| **1 week** | ~5 trading days / 7 calendar days | Short-term; dominated by noise, useful for timing entries |
| **1 month** | ~21 trading days / 30 calendar days | Medium-term; primary decision horizon |
| **6 months** | ~126 trading days / 180 calendar days | Long-term; regime/trend signal, slower to validate |

All three horizons are predicted **jointly from the same input** — the model produces the full probability map in one forward pass.

## Joint price + probability output

The model must predict **both**:

1. **The price itself** — an expected/central price estimate (or full predictive distribution) at each horizon.
2. **The probability** of exceeding each threshold at each horizon.

This is a joint objective: the price estimate and the exceedance probabilities must be consistent with each other (e.g. derived from the same predicted distribution rather than trained as unrelated heads that can contradict). A coherent implementation would model the predictive distribution `p(price(t+h) | x_t)` and read off both the central estimate and `P(price > L)` for any *L*.

## Why this target type

- Maps to prediction type **5 (Probabilistic / Quantiles)** in the [trade-off table](model-selection.md), extended to multiple horizons — it captures volatility ranges and tail risk instead of guessing one number.
- Directly supports decisions: "is the probability of exceeding my target high enough to justify the trade?" is more actionable than "the price will be $X".
- Exceedance probabilities are naturally bounded in [0, 1] and support proper scoring rules (log-loss/Brier score) for evaluation.
- Multi-horizon output forces the model to learn term structure of uncertainty — short horizons should be sharper, long horizons wider.

## Implications for model architecture

- Candidate families shift toward probabilistic forecasters: **DeepAR**, **Temporal Fusion Transformer (TFT)**, **quantile regression** heads, or a distributional output head (e.g. mixture density / Gaussian head) on top of a sequence encoder.
- The LSTM/GRU baseline can be extended with a probabilistic head, but transformers are stronger candidates here — this target gives them a clearer advantage than raw next-bar regression.
- Output layer produces, per horizon: price estimate + exceedance probabilities over a fixed threshold grid (or quantile levels convertible to exceedance probabilities).

## Label construction

- For each training sample at time *t* and horizon *h*: label = whether `price(t+h)` exceeded each threshold *L*. Multi-label binary targets per (horizon, threshold) pair.
- **Leakage rule:** labels use only future prices; inputs use only information available at *t`*. With 6-month horizons, the last ~6 months of data cannot be used for training labels — it becomes pure test/validation territory.
- Data requirement is significant: 6-month labels need 6 months of forward data, so effective training span shrinks accordingly. Weekly/daily data over multiple years is likely needed for robust estimates.

## Evaluation

- **Proper scoring rules** for the probabilities: Brier score / log-loss per (horizon, threshold).
- **Calibration:** reliability diagrams — when the model says 50%, does the event happen ~50% of the time? Per horizon.
- **Price component:** MAE/RMSE on the central estimate vs. persistence baseline.
- **Decision-level:** convert probabilities to trade/no-trade rules and measure simulated P&L (see [Evaluation](evaluation.md) usefulness axis).
- Report all metrics **per horizon** — a model calibrated at 1 week may be miscalibrated at 6 months.

## Open questions

- ~~Fixed threshold grid vs. user-supplied thresholds~~ — **decided: relative thresholds.** The remaining sub-question is the spacing/density of the relative grid (see below).
- ~~Absolute vs. relative thresholds~~ — **decided: relative to spot.** Still open: the spacing of the grid (how many levels, what increments) and how it adapts across instruments/regimes with different volatilities.
- Handling missing future data at series ends (right-censoring for the 6-month horizon).
- Whether horizons share one model or separate heads/experts.
