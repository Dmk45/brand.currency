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

### Threshold grid (decided)

Thresholds are **relative to spot** (percentage moves from the current price) on a **fixed grid**, defined per horizon:

| Level | 1 week | 1 month | 6 months |
| --- | --- | --- | --- |
| ±1% | ✓ | ✓ | ✓ |
| ±2.5% | ✓ | ✓ | ✓ |
| ±5% | ✓ | ✓ | ✓ |
| ±10% | ✓ | ✓ | ✓ |
| ±15% | — | ✓ | ✓ |
| ±20% | — | ✓ | ✓ |
| ±25% | — | — | ✓ |

Shorter horizons use the tighter grid (large moves are rare/impossible over 1 week); longer horizons extend to wider levels. Each horizon gets its own probability distribution over outcomes — not a single point forecast.

**Between grid points:** regression algorithms, plus possibly a second model, will be used to construct a full probability distribution across the grid values — so exceedance probabilities can be estimated at intermediate thresholds, not just the fixed levels.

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

## Architecture: mixture-of-experts per timeframe (decided direction)

The horizons share a common **encoder** (and decoder, if one is used), but different internal parameters per timeframe — a **mixture-of-experts (MoE)** structure where each horizon's expert is responsible for that timeframe's predictions.

- Same overall parameter budget: the model stays one network of fixed total size; capacity is allocated across horizon experts rather than scaling the whole model per horizon.
- Not strictly enforced equal splits — allocation is **adaptive during training** (experts that need more capacity get more), informed by MoE routing techniques. *Note: the team will research MoE further ("MEX"/MoE literature) before finalising the routing/adaptation mechanism.*

## Implications for model architecture

- Candidate families shift toward probabilistic forecasters: **DeepAR**, **Temporal Fusion Transformer (TFT)**, **quantile regression** heads, or a distributional output head (e.g. mixture density / Gaussian head) on top of a shared sequence encoder with per-horizon expert heads.
- The LSTM/GRU baseline can be extended with a probabilistic head, but transformers are stronger candidates here — this target gives them a clearer advantage than raw next-bar regression.
- Output layer produces, per horizon: price estimate + exceedance probabilities over the fixed relative grid (with interpolation between grid points).

## Label construction

- For each training **sample** at time *t* and horizon *h*: the **label** is the set of binary outcomes — did `price(t+h)` exceed each grid threshold? Multi-label binary targets per (horizon, threshold) pair.
- Terminology: a *sample* is one forecast origin (a snapshot of input features at time *t*); a *label* is the ground-truth answer computed from the actual future price — used only during training/evaluation, never as a model input.
- **Leakage rule:** labels use only future prices; inputs use only information available at *t*. With 6-month horizons, the last ~6 months of data cannot be used for training labels — it becomes pure test/validation territory.
- Data requirement is significant: 6-month labels need 6 months of forward data, so effective training span shrinks accordingly. Weekly/daily data over multiple years is likely needed for robust estimates.
- **Right-censoring (decided): drop censored samples.** Any sample whose forward window extends past the end of available price data (or across a data gap) is excluded from training for that horizon — its label is unknown, and treating "did not exceed by data end" as a negative label would inject bias. Consequence: the most recent ~6 months of data is unusable for 6-month-horizon training and serves as test/validation territory instead; datasets must be long enough that the remaining training span is still meaningful.

## Evaluation

- **Proper scoring rules** for the probabilities: Brier score / log-loss per (horizon, threshold).
- **Calibration:** reliability diagrams — when the model says 50%, does the event happen ~50% of the time? Per horizon.
- **Price component:** MAE/RMSE on the central estimate vs. persistence baseline.
- **Decision-level:** convert probabilities to trade/no-trade rules and measure simulated P&L (see [Evaluation](evaluation.md) usefulness axis).
- Report all metrics **per horizon** — a model calibrated at 1 week may be miscalibrated at 6 months.

## Open questions

- ~~Fixed threshold grid vs. user-supplied thresholds~~ — **decided: fixed relative grid** (see table above), with a regression/auxiliary model interpolating the probability distribution between grid values.
- ~~Absolute vs. relative thresholds~~ — **decided: relative to spot**, with the per-horizon grid above.
- ~~Handling missing future data at series ends~~ — **decided: drop censored samples** (see Label construction).
- ~~Whether horizons share one model~~ — **decided direction: shared encoder + per-timeframe expert parameters (MoE)**. Remaining detail: exact routing/adaptation mechanism, pending further MoE research.
