# Commodity Extractor

Turns raw price/supply/demand indicators for **lithium, aluminium and wheat**
into model-ready feature tables.

## What it does

1. Reads the feature registry in `src/features.py` (one row per input param).
2. Pulls each series from its source adapter (`src/extract.py`).
3. Normalises (z-score / min-max / % change) and forward-fills onto a daily grid.
4. Writes one CSV per market: one row per date, one column per feature.

## Run

```bash
python -m src.extract --all --start 2025-01-01 --end 2026-12-31
python -m src.extract --market wheat --start 2024-01-01 --end 2026-12-31
```

Output lands in `out/<market>_features.csv`.

## Output shape

```
date,market,wh_weather_index,wh_rainfall,...,source_status
2025-01-01,wheat,0.92,-1.95,...,"wh_rainfall=sample,..."
```

`source_status` records which columns came from a live API vs the bundled
sample series, so you never mistake synthetic data for real data.

## Wiring real sources

Each adapter in `src/extract.py` is a stub that returns `None` until a key is
set. Add your key as an env var and fill in the call:

| Feature group | Source | Env var |
|---|---|---|
| `wh_*` weather | Met Office DataHub | `METOFFICE_KEY` |
| `wh_ndvi_anomaly`, `wh_soil_moisture`, `al_*` | Copernicus CDS / Sentinel-5P | `COPERNICUS_KEY` |
| `li_*` prices | GFEX / SMM | `SMM_KEY` |

Until then the pipeline runs on deterministic sample data so it is testable
offline.

## Files

```
src/features.py   feature registry (the input params list)
src/extract.py    extractor + normaliser + CSV writer
out/              generated feature tables
```
