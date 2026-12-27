# Project TODO

Compiled task list across all workstreams, ordered by dependency: research and decisions first, then data (done), then model build, training, infrastructure, and release. Check items off as they complete; link evidence (PRs, experiment reports, metric logs) where relevant.

## 1. Research & architecture decisions

- [x] **Architecture decided**: TFT + modified MoE — see [Architecture](design/architecture-tft-moe.md). One model for all timeframes; experts emerge from the parameter-engagement distribution.
- [x] **MoE mechanism implemented**: parameter-level engagement distribution on dense layers (learned + magnitude routing modes), 3 attention sets with router selection — `src/brand_currency_data/models/moe.py`
- [x] **TFT implemented**: VSN / GRN / LSTM encoder-decoder / attention / quantile head — `src/brand_currency_data/models/tft.py`
- [ ] **Routing mechanism bake-off**: compare `routing="learned"` vs `routing="magnitude"` on identical splits once training data is ready
- [ ] **Modified MoE vs standard 3-expert baseline**: implement standard expert-per-horizon baseline for comparison; evaluate on quantile loss per horizon
- [ ] **Threshold x sweep**: tune `moe_threshold` per experiment
- [ ] **Interpolation approach research**: regression algorithms / auxiliary models for producing probabilities between grid points
- [ ] **Triple-Barrier research** (for the direct-trading track): barrier calibration methods, meta-labelling literature

## 2. Data — ✅ complete

- [x] Server acquired and configured (control droplet, storage, access controls)
- [x] Market/instrument and data provider selected; licensing, history, frequency, units verified
- [x] Multi-year dataset collected with sufficient history for 6-month labels
- [x] Data quality checks passed: gaps, revisions, publication delays, missing values documented
- [x] Multi-horizon labelled dataset built and cached

## 3. Model build — end-to-end

Everything needed to go from prepared data to a working prediction. Starts after §1 decisions land.

### 3a. Inputs & features

- [ ] **Decide the feature schema for the model input.** Candidates already collected per country: exchange rates, inflation, interest rates, bond yields, debt-to-GDP, imports/exports, currency in circulation, currency conversion, gold/oil prices, stock market index, electricity price. Select which are model inputs vs. dropped.
- [ ] **Decide feature grouping/encoding.** Current `CurrencyLSTM` uses two per-country branches projected to a shared size. For the new target: single instrument (price series) vs. multi-feature per country — confirm input layout.
- [ ] **Frequency alignment.** Mixed native frequencies (daily/weekly/monthly/annual) must be aligned to a common grid per horizon without lookahead (`merge_asof` backward + ffill already does this — verify it covers the new feature set).
- [ ] **Missing-data policy.** Per-feature rules: ffill limits, drop vs. impute, indicator flags for "stale" observations; audit metadata (`source_*`, `observation_*`, `retrieved_at`) must flow through to training.
- [ ] **Feature engineering (if needed).** Lags, rolling means/stds, returns — decide whether the sequence model learns these itself or we supply them (matters for tree-based baselines which need them explicitly).
- [ ] **Normalization spec.** Training-window-only mean/std per feature (current approach); must be stored in the checkpoint and reused identically at inference.

### 3b. Labels & dataset

- [ ] **Label builder**: for each sample at time `t`, produce binary labels per horizon (1w/1m/6m) × grid threshold (relative % moves), plus the joint price target.
- [ ] **Censoring filter**: drop samples whose forward window exceeds available data or spans a gap.
- [ ] **Threshold grid**: ±1%, ±2.5%, ±5%, ±10% all horizons; +±15%, ±20% for 1-month; +±25% for 6-month.
- [ ] **Sequence windowing**: decide input window length per horizon (can differ per expert); produce (features[t−w:t], labels[t+h]) pairs.
- [ ] **Dataset versioning**: every build records source, retrieval time, schema version, split dates — reproducible from config.

### 3c. Architecture implementation

- [x] Implement TFT + modified MoE skeleton (`models/tft.py`, `models/moe.py`) — VSN/GRN/LSTM/attention/quantile head, parameter-gated dense layers, 3-set attention bank
- [ ] Wire timeframe conditioning end-to-end: `timeframe_ids` per horizon into MoE routers; verify per-timeframe parameter specialization emerges in engagement distributions
- [ ] Implement standard 3-expert MoE baseline for the bake-off comparison
- [ ] Implement joint consistency: price estimate and exceedance probabilities derived from the same predictive distribution (quantile → exceedance mapping)
- [ ] Implement the interpolation component for probabilities between grid points
- [ ] Parameter budget: fixed total size across horizon experts, adaptive allocation per MoE decision

### 3d. Training

- [ ] Multi-horizon loss: per-horizon weighting, proper scoring rules (log-loss/Brier) for probabilities + regression loss for price
- [ ] Chronological train/val/test splits; walk-forward option; untouched final test period
- [ ] Optimiser/schedule, early stopping, checkpointing best-by-validation (existing pattern in `training.py`)
- [ ] Multi-seed runs; record config + metrics per run

### 3e. Inference / prediction-ready

- [ ] **Checkpoint format**: model weights + config + feature schema + normalization stats + threshold grid + horizon definitions + code version — everything needed to reproduce a prediction
- [ ] **Inference entry point**: load checkpoint → prepare latest features → emit probability map JSON per horizon
- [ ] **Output contract**: for each horizon, price estimate + P(exceed) per grid level + interpolated probabilities; include data-as-of timestamp, model version, horizon definitions
- [ ] **Calibration step**: post-hoc calibration (e.g. isotonic/Platt per horizon) fitted on validation data, stored with checkpoint
- [ ] **Abstention rule**: conditions under which the model outputs "no confident prediction" rather than a probability map
- [ ] **Prediction logging**: append-only log of every emitted prediction for later scoring against outcomes

### 3f. Readiness gate

Model is "ready to predict" when: trained checkpoint passes walk-forward eval, beats baselines on held-out period, calibration verified per horizon, inference entry point produces the output contract end-to-end, and predictions are being logged.

## 4. Training & backtesting (broader sweeps)

- [ ] Multi-seed, multi-window sweeps beyond the initial bake-off; record every run's config and metrics
- [ ] Walk-forward / expanding-window validation with a final untouched test period
- [ ] Regime-conditional training/testing windows (pattern windows, geopolitical/economic regimes)
- [ ] Keep split backtesting separate from the current market period
- [ ] Optimisation experiments: early stopping, AMP/mixed precision, larger batch sizes, `torch.compile` (see [Optimisation](design/optimisation.md))

## 5. Infrastructure

- [ ] ~~Deploy CPU control droplet~~ (covered by §2)
- [ ] Set up DigitalOcean Spaces for datasets, checkpoints, logs *(if not already done)*
- [ ] Automate GPU droplet provisioning → training → destruction (RTX 4000 Ada class)
- [ ] Benchmark CPU vs GPU per experiment size; record GPU util/memory, session duration, cost per session
- [ ] Validate ~$24–30/month budget assumption with real session timings
- [ ] Monitoring/alerting on training runs and prediction pipeline

## 6. Evaluation

- [ ] Implement metrics: Brier score / log-loss per (horizon, threshold); calibration/reliability diagrams; price-component MAE/RMSE vs persistence; per-horizon reporting
- [ ] Implement baselines: persistence, mean/median, momentum rule, gradient-boosted trees control
- [ ] Build market simulator for decision-level evaluation (fixed sizing, spread/slippage)
- [ ] Run the ~£10 (possibly simulated) profit test with pre-registered rules
- [ ] Score logged predictions against outcomes as they mature (esp. 6-month horizon lag)
- [ ] Per-regime metric breakdowns; identify data gaps / underperforming market states

## 7. Direct-trading track (separate)

- [ ] Define action space (long/short/flat? sizing?) and reward (barrier outcome vs risk-adjusted net profit)
- [ ] Implement Triple-Barrier labelling: upper profit-take / lower stop-loss / vertical time limit; calibrate barriers per market/regime
- [ ] Decide whether trading model is meta-label stage on top of prediction model or standalone
- [ ] Define how transaction costs and bankroll constraint enter labels/loss

## 8. Product / release

- [ ] Choose open-source vs free-service delivery model
- [ ] Finalise user-facing prediction output format (contract defined in §3e)
- [ ] Recruit initial user cohort; collect outcomes + satisfaction feedback
- [ ] No unsupported performance claims in any public material
- [ ] Select project license; audit dataset licensing before distribution

## 9. Housekeeping

- [ ] Crypto/Kalshi experiment: decide whether it continues, merges, or is archived
- [ ] Sentiment pipeline: scoring + feature joining currently unimplemented — decide scope (candidate input feature for §3a if revived)
- [ ] Update README/docs as decisions land
