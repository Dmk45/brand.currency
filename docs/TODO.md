# Project TODO

Compiled task list across all workstreams. Check items off as they complete; link evidence (PRs, experiment reports, metric logs) where relevant.

## 1. Prediction target & labelling

- [ ] Finalise the exceedance-probability target spec (see [Prediction Target](design/prediction-target.md)) — mostly decided; confirm remaining details
- [ ] Implement label construction: per-sample, per-horizon (1w / 1m / 6m), per-grid-threshold binary labels from future prices
- [ ] Implement right-censoring filter: drop samples whose forward window exceeds available data
- [ ] Implement relative-threshold grid: ±1%, ±2.5%, ±5%, ±10% for all horizons; ±15%, ±20% added for 1-month; ±25% added for 6-month
- [ ] Build the interpolation component: regression algorithm(s) + possibly a second model to produce a full probability distribution between grid points
- [ ] Ensure labels use only future prices and inputs use only information available at prediction time (leakage audit)

## 2. MoE / architecture research

- [ ] Research mixture-of-experts (MoE) literature: routing mechanisms, adaptive capacity allocation, load balancing, expert-choice vs token-choice routing
- [ ] Decide MoE routing/adaptation mechanism for per-timeframe experts (shared encoder, per-horizon expert params, fixed total param budget)
- [ ] Evaluate candidate base architectures for the probabilistic multi-horizon target: DeepAR, TFT, quantile heads, distributional head (mixture density / Gaussian) on LSTM/GRU/Transformer encoder
- [ ] Run architecture bake-off on identical splits; keep LSTM baseline and simple baselines as controls
- [ ] Decide whether direct-trading track ([Direct Trading](design/direct-trading.md)) shares the encoder or is a separate model

## 3. Data

- [ ] Acquire server (immediate priority — blocks serious training/testing)
- [ ] Select market/instrument and data provider; verify licensing, history length, frequency, units
- [ ] Extend data collection beyond ~3-month windows — multi-year daily/weekly history needed for 6-month labels
- [ ] Verify data quality: gaps, revisions, publication delays, missing values
- [ ] Build the multi-horizon labelled dataset; cache prepared outputs for repeated training

## 4. Training & backtesting

- [ ] Implement multi-horizon training loop (per-horizon losses, joint price + probability outputs)
- [ ] Implement walk-forward / expanding-window validation with a final untouched test period
- [ ] Implement regime-conditional training/testing windows (pattern windows, geopolitical/economic regimes)
- [ ] Keep split backtesting separate from the current market period
- [ ] Add early stopping, AMP/mixed precision, larger batch sizes, `torch.compile` experiments (see [Optimisation](design/optimisation.md))
- [ ] Multi-seed, multi-window sweeps; record every run's config and metrics

## 5. Infrastructure

- [ ] Deploy CPU control droplet: data collection, dataset prep, config management, training coordination, prediction log
- [ ] Set up DigitalOcean Spaces for datasets, checkpoints, logs
- [ ] Automate GPU droplet provisioning → training → destruction (RTX 4000 Ada class)
- [ ] Benchmark CPU vs GPU per experiment size; record GPU util/memory, session duration, cost per session
- [ ] Validate ~$24–30/month budget assumption with real session timings
- [ ] Access controls, backups, logging, repeatable deployment

## 6. Evaluation

- [ ] Implement metrics: Brier score / log-loss per (horizon, threshold); calibration/reliability diagrams; price-component MAE/RMSE vs persistence; per-horizon reporting
- [ ] Implement baselines: persistence, mean/median, momentum rule, gradient-boosted trees control
- [ ] Build market simulator for decision-level evaluation (fixed sizing, spread/slippage)
- [ ] Run the ~£10 (possibly simulated) profit test with pre-registered rules
- [ ] Set up prediction log: as-of dates, target dates, model version, outcomes
- [ ] Per-regime metric breakdowns; identify data gaps / underperforming market states

## 7. Direct-trading track (separate)

- [ ] Define action space (long/short/flat? sizing?) and reward (barrier outcome vs risk-adjusted net profit)
- [ ] Implement Triple-Barrier labelling: upper profit-take / lower stop-loss / vertical time limit; calibrate barriers per market/regime
- [ ] Decide whether trading model is meta-label stage on top of prediction model or standalone
- [ ] Define how transaction costs and bankroll constraint enter labels/loss

## 8. Product / release

- [ ] Choose open-source vs free-service delivery model
- [ ] Define user-facing prediction output format: target, horizon, data timestamp, model version, uncertainty/abstention behaviour
- [ ] Recruit initial user cohort; collect outcomes + satisfaction feedback
- [ ] No unsupported performance claims in any public material
- [ ] Select project license; audit dataset licensing before distribution

## 9. Housekeeping

- [ ] Crypto/Kalshi experiment: decide whether it continues, merges, or is archived
- [ ] Sentiment pipeline: scoring + feature joining currently unimplemented — decide scope
- [ ] Update README/docs as decisions land
