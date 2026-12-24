# Evaluation & Impact Measurement

The project is judged on two axes: **effectiveness** (does it predict accurately?) and **usefulness** (does it help real users / produce benefit?).

## 1. Effectiveness — mathematical performance

### Required metrics

For **continuous-value forecasts** (current currency target):

- MAE and RMSE in the target's original units (already computed in `training.py` on the validation set).
- Directional accuracy: sign of predicted change vs. previous observation (already computed).
- Skill vs. baselines: `mae_skill_vs_persistence` is already reported; extend the same comparison to moving-average and directional baselines.

For **classification forecasts** (directional up/down, or triple-barrier labels if that target is adopted):

- Class balance, confusion matrix, balanced accuracy, precision, recall, F1.
- Compare against majority-class and naive directional baselines.

For **probabilistic forecasts** (if quantile output is adopted):

- Pinball loss per quantile, empirical coverage of prediction intervals, calibration plots.

### Protocol requirements

- Chronological evaluation only; walk-forward where practical; one final untouched test period.
- Report metrics **by time period/regime**, not just overall — a model that only works in one regime must be visible.
- Every experiment logs: target definition and horizon, data source and retrieval time, feature schema, preprocessing/label rules, split dates, model/config version, random seed, metrics.
- Use only information available at prediction time; audit for publication delays, revisions, missing data, contract rolls, and label leakage.

### Baselines (mandatory)

1. **Persistence** — predict the last observed value (already implemented).
2. **Mean/median of training window.**
3. **Simple directional rule** (e.g. momentum over N bars).
4. **Gradient-boosted trees** on the same features — a strong, cheap control for any neural model.

A candidate model is only "effective" if it beats these consistently across more than one period and regime.

## 2. Usefulness — real-world benefit

### Small-capital profit test

- Allocate a small amount of money — likely **~£10**, possibly simulated — and attempt to generate profit strictly from model predictions.
- Rules: fixed, pre-registered position sizing; realistic spread/slippage; log every prediction with its as-of timestamp, model version, and outcome.
- Purpose: verify that statistical skill survives transaction costs and that the pipeline produces actionable signals, not just low loss values.

### Open service / crowdsourced evaluation

Making the service open source or free serves the evaluation itself:

- Others' prediction and trading records (whether they profit or not) identify **data gaps** and **market states where the model underperforms**, and reveal where it is strong.
- User satisfaction measures how useful the model is in practice — collect structured feedback alongside outcomes.
- Any public release must label predictions with target, horizon, data timestamp, model version, evaluation period, known limitations, and uncertainty/abstention behaviour. No unsupported performance claims.

### What "useful" means concretely

- Predictions beat baselines out-of-sample across regimes (effectiveness precondition).
- A user following the predictions with small capital does not lose to costs/baselines (profit test).
- Users can interpret outputs (direction, horizon, confidence) and report whether they were actionable (satisfaction).
- Failure modes are identifiable and logged (per-regime metrics + user reports), enabling targeted fixes rather than vague "the model is bad" outcomes.

## Responsible-use notes

This is an experimental forecasting project, not financial advice. Forecasts are uncertain; publish limitations alongside any user-facing output. Do not present current results as evidence of investment performance.
