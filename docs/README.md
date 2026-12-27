# Brand Currency — Design Documentation

This directory contains the project's design documentation. It expands on the open design questions for the forecasting system: model selection, training strategy, hardware integration, optimisation, and evaluation.

> **Note on model naming:** Some earlier documents and notes refer to the project as using an LSTM. The model architecture is still under evaluation — LSTM, transformer-based models, and other sequence models are all candidates. This documentation treats the model type as an open decision driven by the prediction target, not a fixed choice. See [Model Selection](design/model-selection.md).

## Documents

| Document | Contents |
| --- | --- |
| [TODO](TODO.md) | Full task list across all workstreams |
| [Model Selection](design/model-selection.md) | Candidate architectures (LSTM, GRU, transformers, gradient-boosted trees, statistical baselines), the prediction-type trade-off table, and the decision framework for choosing a model |
| [Training Strategy](design/training-strategy.md) | Training curriculum, backtesting protocol, regime/windowed training, and data-split policy |
| [Hardware & CUDA Integration](design/hardware-cuda.md) | PyTorch device handling, CUDA usage, the DigitalOcean cloud proposal, and infrastructure cost plan |
| [Optimisation](design/optimisation.md) | Approaches to reduce training time, compute, and data requirements |
| [Evaluation & Impact](design/evaluation.md) | Mathematical performance metrics, baselines, and the usefulness/profitability testing approach |
| [Direct Trading Approach](design/direct-trading.md) | Separate track: training the model to output trade decisions directly (e.g. via Triple-Barrier labels) instead of price predictions |
| [Prediction Target](design/prediction-target.md) | Proposed output for the price-prediction model: multi-horizon (1w/1m/6m) exceedance probabilities jointly predicted with the price |
| [Architecture: TFT + Modified MoE](design/architecture-tft-moe.md) | Decided model architecture: Temporal Fusion Transformer with parameter-level MoE gating and 3 attention sets |

## Project context summary

- **Goal:** Build a general forecasting model for the campus to predict prices — currencies first, with stocks and futures (e.g. LME metals) as candidate targets.
- **Effectiveness** is measured mathematically: prediction accuracy against baselines on held-out chronological data.
- **Usefulness** is measured by deploying a small amount of capital (likely ~£10, possibly simulated) using model predictions, and by making the service open source/free so users' outcomes, feedback, and identified data gaps can be measured.
- **Current status:** The currency-pair pipeline and an experimental two-branch LSTM are implemented; the crypto/Kalshi experiment uses a small MLP. Server acquisition is the immediate blocker for wider training and testing.

For implementation details, see the [main README](../README.md), [`DATASET_README.md`](../DATASET_README.md), and [`SENTIMENT_README.md`](../SENTIMENT_README.md).
