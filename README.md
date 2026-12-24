# Brand Currency

Brand Currency is a research project for collecting market and economic data, preparing time-series datasets, and testing machine-learning forecasts. The repository implements a country/currency data pipeline and experimental models, including a currency-pair LSTM and a separate Kalshi/BTC price experiment. It does not yet host a production prediction service.

## Project status and direction

The working implementation forecasts an exchange rate for an **ordered pair of currencies**. Older design notes about grouping countries by conflict exposure are not part of the current executable pipeline.

The next product decision is what the project should predict. Currency rates are the implemented baseline; stocks and futures are candidates for evaluation, not supported targets yet. In particular, the futures research below is an initial investigation and does not mean that an instrument, provider, or prediction target has been selected.

The immediate delivery priority is to acquire and configure a server before winter break. Model selection and broader user testing depend on first settling the prediction target, data source, and evaluation approach.

## What is implemented

The current Python package is under [`src/brand_currency_data`](src/brand_currency_data). Its main workflow is:

1. **Collect numeric data** for one country and currency. The pipeline retrieves economic indicators, market series, and exchange rates from public providers and writes one CSV per feature.
2. **Build an ordered pair** from two country datasets. It aligns their features and creates a directional exchange-rate target. Pair order is meaningful: GBP then RUB predicts RUB per GBP; reversing the inputs creates a different example.
3. **Prepare time-series windows and train** an experimental PyTorch LSTM. The model projects each country's feature set into a branch representation, joins the branches, and processes the sequence to predict the next exchange-rate value.
4. **Save a checkpoint and validation results.** Training uses chronological train/validation splits, training-only normalization, a persistence baseline, and exchange-rate error and directional metrics.

The collector preserves providers' native data frequencies rather than inventing daily observations for monthly or annual series. Dataset rows include source and timing metadata so that availability, forward filling, and projections can be audited. Pair preparation aligns features to target dates using observations available on or before each date.

The repository also includes a Docker image for running the training CLI. It is not a hosted server, web application, inference API, or automated prediction scheduler. The pipeline can download PDF documents from a manifest, but sentiment scoring and joining sentiment features are not implemented.

## Design documentation

Open design questions — model selection, training strategy, hardware/CUDA plan, optimisation, and evaluation — are documented under [`docs/`](docs/README.md).

## Repository map

| Path | Purpose |
| --- | --- |
| [`src/brand_currency_data/pipeline.py`](src/brand_currency_data/pipeline.py) | Numeric collection, document download, and ordered-pair dataset commands |
| [`src/brand_currency_data/training.py`](src/brand_currency_data/training.py) | Pair preparation, windowing, training, validation, and checkpoint output |
| [`src/brand_currency_data/model.py`](src/brand_currency_data/model.py) | Two-branch currency-pair LSTM |
| [`src/brand_currency_data/crypto/`](src/brand_currency_data/crypto/) | Kalshi history collection, Coinbase BTC price targets, and a separate PyTorch forecaster |
| [`DATASET_README.md`](DATASET_README.md) | Detailed data sources, schema, commands, and dataset handling rules |
| [`SENTIMENT_README.md`](SENTIMENT_README.md) | Sentiment-document workflow notes |
| [`Dockerfile`](Dockerfile) | Container image for the CPU-compatible training command |
| `data/processed/` | Example collected data, arranged by country |
| `data/pairs/` | Example ordered-pair data and metadata |
| `artifacts/` | Location for locally generated model checkpoints and reports |

Generated datasets and model artifacts should be checked for licensing and sensitivity before sharing or committing them.

## Run the current currency experiment

The project targets Python 3.12. From the repository root, create an environment and install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

Collect a year's worth of data for the United States:

```powershell
py -m brand_currency_data.pipeline numeric `
  --country USA `
  --currency USD `
  --days 365 `
  --debt-years 5 `
  --out data/processed
```

Collect data for a second country, then create an ordered pair. This example predicts RUB per GBP:

```powershell
py -m brand_currency_data.pipeline numeric `
  --country GBR `
  --currency GBP `
  --days 365 `
  --out data/processed

py -m brand_currency_data.pipeline numeric `
  --country RUS `
  --currency RUB `
  --days 365 `
  --out data/processed

py -m brand_currency_data.pipeline pair `
  --first-dir data/processed/GBR `
  --second-dir data/processed/RUS `
  --first-country GBR `
  --second-country RUS `
  --first-currency GBP `
  --second-currency RUB `
  --out data/pairs/GBR_RUS
```

Train the experimental LSTM:

```powershell
py -m brand_currency_data.training `
  --pair-dir data/pairs/GBR_RUS `
  --window 30 `
  --epochs 30 `
  --output artifacts/currency_lstm.pt
```

These commands demonstrate the implemented currency workflow only. For date-range options, feature definitions and sources, output columns, model options, validation details, and Docker usage, see [`DATASET_README.md`](DATASET_README.md).

## Run the Kalshi/BTC experiment

The crypto experiment is separate from the country/currency LSTM. It collects Kalshi market history, fetches Coinbase price targets aligned to each Kalshi timestamp and lookahead, and trains the experimental PyTorch forecaster. No Zig or ModelWork2 dependency is used.

```powershell
New-Item -ItemType Directory -Force data\raw\crypto | Out-Null
$env:PYTHONPATH = "src"

py -m brand_currency_data.crypto.kalshi_crypto_pipeline `
  --crypto BTC `
  --days 120 `
  --output data\raw\crypto\kalshi_training_120d_dataset.json

py -m brand_currency_data.crypto.btc_price_dataset `
  --crypto BTC `
  --days 120 `
  --align-with data\raw\crypto\kalshi_training_120d_dataset.json `
  --output data\raw\crypto\btc_price_120d_dataset.json

py -m brand_currency_data.crypto.crypto_model_pytorch `
  --kalshi data\raw\crypto\kalshi_training_120d_dataset.json `
  --btc-prices data\raw\crypto\btc_price_120d_dataset.json
```

Generated datasets are stored under the ignored `data/raw/` directory. The model and collector CLIs can be run with `--help` to see their options.
Run the migrated collector tests with `py -m unittest discover -s tests -p "test_crypto*.py"`.

## Evaluation approach

Predictions must be evaluated on chronological data, never on a random split that can expose future observations to training. Experiments should use walk-forward or expanding-window validation where practical, and preserve a final untouched test period.

For continuous-value forecasts, record at least MAE and RMSE in the target's original units and compare with a simple baseline such as the last observed value. For direction forecasts, record class balance, confusion matrix, balanced accuracy, precision, recall, and F1, and compare with majority-class and simple directional baselines. Report results by time period as well as overall so that a model that only works in one regime is visible.

Every experiment should record the target definition and horizon, data source and retrieval time, feature schema, preprocessing and label rules, split dates, model/configuration version, random seed, and metrics. Use only information available at each prediction time; explicitly check for publication delays, revised data, missing values, contract rolls, and other possible leakage.

## Future options to evaluate

These are research options, not decisions or implemented capabilities. Keep the existing feature-level currency model and a simple baseline as controls. Compare alternatives on the same time periods and with documented, repeatable inputs before choosing one.

### 1. Reduce all inputs to a single weighted coefficient

Instead of supplying multiple parameters to the model, normalize the selected inputs and combine them into one scalar feature using explicit user-provided weights. Test whether this reduces complexity without discarding useful information.

Questions and tests:

- Define the scale, direction, missing-data handling, and permitted range for every input and weight.
- Compare the weighted coefficient against the unaggregated feature set and against simple baselines.
- Keep weights fixed and versioned for each experiment; do not tune them using the test period.
- Measure whether the coefficient remains interpretable and stable across different market regimes.

This may simplify a model, but aggregation can hide interactions or opposing signals. A single coefficient should not be assumed to improve forecast quality.

### 2. Predict increase or decrease instead of an exact price

Replace a numeric price target with a binary label for whether the target price rises or falls over a defined horizon. This requires rebuilding the labels and datasets from dated prices, and specifying how unchanged prices are treated. A neutral class or a minimum-change threshold may be worth testing if small price noise makes the labels unstable.

Questions and tests:

- Define the reference price, forecast horizon, return formula, and exact rule for up, down, and unchanged observations.
- Generate labels using only future target values; ensure those values never enter the input features.
- Measure class balance and compare with majority-class and naive direction baselines.
- Evaluate balanced accuracy, precision, recall, F1, and the confusion matrix, not accuracy alone.
- Compare the classification result with the continuous-price model's directional accuracy over the same dates.

### 3. Choose the market and prediction target

Choose which market to forecast before building a new data pipeline. Candidates raised so far include futures and stocks; the current implementation is for currency pairs. Each market needs its own target definition, data provider, history, schema, and handling of market-specific events.

For any candidate, establish data availability and licensing, update frequency, history length, units and quote convention, missing-data policy, and a prediction horizon before model work. Futures additionally require a precise exchange/instrument and contract-month policy, including how expiry and rolling between contracts are represented. For stocks, document the selected instrument or index and whether prices are adjusted for dividends and splits.

#### Initial futures research notes

The following is a starting point from the project's research notes dated 16 November 2026, not an independently verified data feed or final recommendation. The notes identify the London Metal Exchange (LME) as a possible source of metal and ferrous futures benchmarks, while emphasizing that a London-based exchange does not make the underlying commodity exclusively UK-produced.

- Established base-metal benchmarks named in the notes: copper, aluminium, nickel, zinc, lead, and tin.
- More specialised contracts named in the notes: cobalt, lithium hydroxide, molybdenum, alumina, aluminium alloy, and North American special aluminium alloy (NASAAC).
- Ferrous contracts named in the notes include regional hot-rolled coil, steel rebar, and steel scrap contracts.
- Suggested research shortlist: cobalt, lithium hydroxide, molybdenum, and tin, with copper and aluminium as established comparison markets.
- The notes describe a limited set of LME-referenced OTC products at Interactive Brokers, but broker access, contract coverage, liquidity, eligibility, and product terms must be checked directly. OTC products are not the same as exchange-listed contracts.

Before selecting a futures target, verify the current contract specifications, listing and trading status, historical data access, licensing, liquidity, and any broker or exchange restrictions. Public delayed prices and warehouse reports may support research but may not provide the licensed historical series needed for model training. Useful starting references are the [LME metals pages](https://www.lme.com/en/Metals), [LME market data](https://www.lme.com/en/Market-data), [LME warehouse and stocks reports](https://www.lme.com/en/Market-data/Reports-and-data/Warehouse-and-stocks-reports), and the [USGS National Minerals Information Center](https://www.usgs.gov/centers/national-minerals-information-center). These references do not establish that the project has permission to redistribute or use the underlying data.

## Work timeline: now through summer break

This is a target plan based on the milestones provided, using the current date (November 2026) to make the seasons concrete. Dates are planning targets and may move; the server is the immediate priority.

| Target period | Work and decision | Evidence of completion |
| --- | --- | --- |
| **By the start of winter break (December 2026)** | Choose what to predict: currency, a stock/index, or a specific futures instrument; define target, direction/price output, and forecast horizon. Identify an accessible data source and check usage terms. | Written target/data decision and a small sample dataset with known units, dates, and labels. |
| **Before winter break (December 2026)** | Acquire and configure the server. Set up access controls, runtime, storage, backups, logs, and a repeatable deployment process. Establish a baseline collection-and-training run. | Server can be reached by the project team; a documented end-to-end run can produce versioned data and a model artifact. |
| **Winter break to February 2027** | Validate the chosen source's historical coverage and data quality; define preprocessing and label rules. Implement the necessary dataset changes, including binary labels if that option is selected. | Reproducible dataset build, data-quality checks, and leakage-safe chronological splits. |
| **By March 2027** | Start evaluating and recording dated predictions. Test the existing model/baselines and the three options above where they apply; keep results comparable. | Prediction log with as-of dates, target dates, model version, actual outcomes when available, and baseline metrics. |
| **March through spring 2027** | Continue walk-forward tests across more than one period and market regime. Investigate errors, data gaps, and whether the model beats simple baselines consistently. | Comparable experiment results and a documented list of limitations and follow-up tests. |
| **After spring, before summer break (approximately May-June 2027)** | Select an effective approach based on out-of-sample results, or keep the baseline and continue research if no candidate is sufficiently reliable. | Recorded model/target decision with supporting metrics, limitations, and a reproducible training/evaluation configuration. |
| **By summer break (approximately June-July 2027)** | Stabilize the server workflow, monitoring, documentation, and prediction review process; prepare a controlled test release. | Repeatable scheduled or manually triggered runs, basic failure alerts, and a clear test protocol. |
| **By the end of 2027** | Recruit users and expand prediction testing in a controlled way; collect feedback and monitor performance before considering broader release. | A small user cohort can access or review predictions, with feedback and outcomes logged and no unsupported performance claims. |

## Responsible use and limitations

This is an experimental forecasting project, not financial advice or a trading system. Forecasts are uncertain and should not be presented as guaranteed outcomes. Before any user-facing trial, publish the target and horizon, data timestamp, model version, evaluation period, known limitations, and appropriate uncertainty or abstention behavior. Do not treat the current model or the unverified futures research notes as evidence of investment performance.

## License

No project license has been selected. Check source-data terms and choose a project license before distributing the code or datasets.
