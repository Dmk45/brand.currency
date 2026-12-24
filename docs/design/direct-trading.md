# Direct Trading Approach (Separate Track)

> **Status:** Separate idea, split out from the main price-prediction track for now. This document captures the concept; details will be expanded later.

## Concept

Instead of training a model to predict a price (or price change) and then deriving a trade decision externally, train the model to output **trade decisions directly**. The model learns which trades it should predict — e.g. enter long, enter short, or stay flat — rather than forecasting a continuous value.

This reframes the learning problem: the target becomes an actionable label instead of a numerical forecast, which aligns the loss function with the actual objective (profitable trades) rather than a proxy (price accuracy).

## Why this differs from price prediction

| Aspect | Price prediction (current track) | Direct trading (this track) |
| --- | --- | --- |
| Model output | Continuous value (next price / return / quantiles) | Discrete action (buy / sell / hold, or barrier-labelled outcome) |
| Loss function | Regression loss (Huber/MSE/Pinball) | Classification or trading-aware loss (e.g. cross-entropy on barrier labels, profit-weighted loss) |
| What is optimised | Point accuracy | Decision quality under transaction costs |
| Failure mode | Accurate prices but untradeable signals | Directly optimises trade outcomes; harder to interpret *why* |

## Where the Triple-Barrier Method fits

The **Triple-Barrier Method** is the natural labelling scheme for this track:

- Each observation is labelled by which barrier is touched first: **upper** (profit-take), **lower** (stop-loss), or **vertical** (time limit expires).
- This produces 3-class targets that encode trade viability — the model predicts the *outcome class* of a prospective trade, not a price.
- It naturally supports meta-labelling: a primary signal generator proposes trades, and a second-stage model predicts whether each trade hits its profit barrier before its stop — filtering out low-quality signals.
- Barrier parameters (profit-take distance, stop-loss distance, time horizon) become key hyperparameters that must be calibrated per market/regime — see the trade-off table in [Model Selection](model-selection.md).

Other labelling schemes worth considering for this track: directional classification (up/down), fixed-horizon return sign, and profit-threshold labels (only label trades whose expected move exceeds costs).

## Open questions (to be expanded)

- **Action space:** 3-class (long/short/flat)? Binary with side chosen separately? Include position sizing?
- **Reward definition:** raw barrier outcome, risk-adjusted return, or profit net of spread/slippage?
- **Costs:** how transaction costs, spread, and the ~£10 bankroll constraint enter the label or loss.
- **Evaluation:** classification metrics (precision/recall/F1 on barrier classes) *plus* simulated P&L — accuracy on labels is not the same as profitable trading.
- **Relationship to the prediction track:** does the direct-trading model replace price prediction, or sit on top of it as a meta-label/filter stage?

## Relationship to existing docs

- Prediction-type trade-offs and the Triple-Barrier row: [Model Selection](model-selection.md)
- Evaluation metrics for classification targets: [Evaluation](evaluation.md)
- Regime/windowed training and backtesting protocol still apply: [Training Strategy](training-strategy.md)
