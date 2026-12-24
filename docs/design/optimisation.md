# Optimisation

Goal: make training faster and cheaper in compute and data, without sacrificing out-of-sample accuracy. Apply these in order of leverage.

## 1. Model-level

- **Prefer the smallest model that beats baselines.** The current `CurrencyLSTM` is already small (branch_size 32, hidden 64, 2 layers ≈ tens of thousands of parameters). GRU variants and single-layer models are cheaper still.
- **Right-size the window.** `window=30` is a starting point; shorter windows reduce sequence length linearly in LSTM compute. Sweep window sizes and keep the shortest that preserves accuracy.
- **Trim features.** `prepare_pair` currently feeds every aligned feature into the projections. Dropping low-value features (see feature-importance checks or ablation) reduces input width and noise.
- **Consider aggregated-window targets** (prediction type 3 in [Model Selection](model-selection.md)) — same single-scalar output cost as next-bar but smoother targets often need fewer epochs to converge.

## 2. Training-loop level

Already implemented in `training.py`: AdamW with weight decay, SmoothL1 (Huber) loss, gradient clipping, best-checkpoint-by-validation selection, chronological splits, training-only normalisation.

Additional options:

- **Early stopping** on validation loss to cut wasted epochs (currently runs the full `--epochs`).
- **Mixed precision (AMP)** via `torch.cuda.amp.autocast` — roughly 1.5–2× speedup on CUDA for matrix-heavy models, minimal accuracy impact at this scale.
- **Larger batch size** once on GPU — the current default `batch_size=32` is conservative; GPU utilisation will be low. Batch 128–256 typically improves throughput with few steps.
- **LR schedule / fewer epochs:** small models on small data often converge in tens of epochs; sweep `epochs` down rather than up.
- **`torch.compile`** (PyTorch 2.x) for additional kernel fusion on CUDA — cheap to try, verify speedup empirically.

## 3. Data-level

- **Sub-sample negative/flat regimes** if one regime dominates the dataset.
- **Aggregate to lower frequency** (e.g. weekly bars) to shrink sequence count while keeping the same calendar span — trades resolution for coverage.
- **Feature selection / the weighted-coefficient option** (README "Future options" #1): collapsing inputs to one scalar reduces input dimensionality but risks hiding interactions — test against the unaggregated set.
- **Curriculum ordering:** train on pattern-specific windows first (see [Training Strategy](training-strategy.md)), which can reach useful accuracy with far fewer samples than pooled training.

## 4. Infrastructure-level

- **On-demand GPU only** (see [Hardware & CUDA](hardware-cuda.md)) — the single biggest cost lever is not paying for idle GPU time.
- **Cache prepared datasets.** `prepare_pair` alignment is CPU-bound pandas work; cache its output so repeated training sweeps skip data prep.
- **Checkpoint reuse / warm starts** for hyperparameter sweeps instead of training from scratch each run.
- **Benchmark CPU vs GPU** per experiment size — below a few thousand sequences, CPU may be faster end-to-end once provisioning overhead is counted.

## Measurement

Record for every run: wall-clock time, device, GPU utilisation/memory (via `torch.cuda.max_memory_allocated` or `nvidia-smi`), epochs to best validation loss, and final metrics. Only claim an optimisation works if it reduces time/cost **and** holds accuracy on the same chronological test split.
