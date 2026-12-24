# Training Strategy

## Goals

Train a model that generalises across market regimes rather than memorising one period. The strategy combines three ideas: a staged curriculum, walk-forward backtesting, and regime-conditional training/testing windows.

## Training curriculum

### Stage 1 — Baseline and smoke tests

- Train the current two-branch `CurrencyLSTM` (or the leading candidate) on a single ordered pair using a short window (default `window=30` observations) and modest epochs (~30–100).
- Purpose: verify the pipeline end-to-end, measure wall-clock training time, GPU/CPU utilisation, and confirm the model beats the persistence baseline.
- Data: as little as ~3 months of target observations can produce a trainable set of sliding windows, though results at this size should be treated as indicative only.

### Stage 2 — Multi-seed, multi-window sweeps

- Repeat training across several random seeds and window sizes to separate real signal from seed luck.
- Record every run's config and metrics (see [Evaluation](evaluation.md)).
- Keep the best checkpoint **by validation loss only** — the current `training.py` already does this and saves normalization statistics inside the checkpoint for consistent inference.

### Stage 3 — Walk-forward / expanding-window training

- Retrain (or continue training) on rolling origins so the model is always evaluated on data newer than anything it has seen.
- This is the primary defence against the regime-overfitting problem described below.

### Stage 4 — Regime-conditional training and testing

Train and test within specific market conditions rather than pooling everything:

- **Pattern windows:** train only on segments exhibiting a specific market pattern (e.g. trending vs. ranging, high vs. low volatility), then test within the same pattern.
- **Geopolitical/economic regime windows:** restrict both training and testing to periods with comparable circumstances (e.g. same central-bank policy phase, same crisis type). The project notes explicitly call for testing "within a short enough window during similar geopolitical circumstances."
- **Split backtesting from the current market:** hold out the most recent period entirely; never let current-market data influence training when evaluating on it.

## Backtesting protocol

1. **Chronological splits only.** Never random-shuffle time series — a random split leaks future information into training. The current implementation uses a chronological train/validation split (`validation_fraction`) and normalisation statistics computed on the training portion only.
2. **Walk-forward evaluation.** Slide the train/test boundary forward; each test fold must post-date its training fold.
3. **Preserve a final untouched test set** covering the most recent regime, evaluated once at the end.
4. **Check for leakage explicitly:** publication delays, revised economic data, lookahead in feature alignment (`merge_asof` with `direction="backward"` already enforces availability-at-date semantics), contract rolls for futures, and label construction using only future target values.
5. **Simulated trading checks.** In addition to statistical metrics, run predictions through a simple market simulator: fixed position sizing, realistic spread/slippage assumptions, and a small bankroll (~£10, possibly simulated money) to sanity-check that directional skill survives transaction costs.

## Data notes

- The pipeline preserves providers' native frequencies (daily, monthly, annual) and aligns features to target dates using only observations available on or before each date, with audit metadata (`source_*`, `requested_*`, `observation_*`, `retrieved_at`).
- For short-horizon targets, ~3 months of daily data yields ~90 target rows; with `window=30` that is only ~60 usable sequences — enough for a smoke test, not for conclusions. Longer histories or aggregated (e.g. weekly) targets will be needed for robust evaluation.
