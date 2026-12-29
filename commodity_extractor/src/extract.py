"""Extractor: pull raw indicator data, normalise, and emit model-ready CSVs.

Usage:
    python -m src.extract --market wheat --start 2024-01-01 --end 2026-12-31
    python -m src.extract --all --out out/

Design notes
------------
* Every source is behind a small adapter function so a real API client can be
  dropped in without touching the pipeline.
* If a source is unreachable (no API key, offline, rate-limited), the adapter
  falls back to the bundled sample series in data/ so the pipeline still runs
  end to end. The `source_status` column records which path was used.
* Output is one row per (date, market) with one column per feature, plus the
  target price column. That is the shape a tabular model expects.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import random
import statistics
from pathlib import Path

from .features import FEATURES, MARKETS, by_market

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "out"


# --------------------------------------------------------------------------
# Source adapters. Replace the body with a real HTTP call when keys exist.
# --------------------------------------------------------------------------
def fetch_series(feature, start: dt.date, end: dt.date):
    """Return list[(date, value)] for a feature.

    Tries the live source first; falls back to bundled sample data.
    """
    live = _try_live(feature, start, end)
    if live:
        return live, "live"
    return _sample_series(feature, start, end), "sample"


def _try_live(feature, start, end):
    """Placeholder for real API calls.

    Wire these up as you get keys:
      - Met Office DataHub  -> wh_* weather features
      - Copernicus CDS      -> wh_ndvi_anomaly, wh_soil_moisture, al_* satellite
      - GFEX / SMM          -> li_* prices
    Return None when no key is configured so the sample path runs.
    """
    key = os.environ.get("METOFFICE_KEY")
    if feature.market == "wheat" and feature.kind == "weather" and key:
        # real implementation goes here
        return None
    return None


def _sample_series(feature, start, end):
    """Deterministic synthetic series so the pipeline is testable offline."""
    rng = random.Random(f"{feature.name}:{start.isoformat()}")
    days = (end - start).days + 1
    step = {"daily": 1, "weekly": 7, "monthly": 30, "quarterly": 90,
            "annual": 365, "event": 30, "per model": 30}.get(feature.frequency, 1)
    base = {
        "price": 100.0, "supply": 50.0, "demand": 40.0,
        "weather": 10.0, "satellite": 0.5, "derived": 1.0,
    }.get(feature.kind, 1.0)
    out = []
    val = base
    for i in range(0, days, step):
        d = start + dt.timedelta(days=i)
        drift = rng.uniform(-0.02, 0.02) * base
        val = max(0.0, val + drift)
        out.append((d, round(val, 4)))
    return out


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------
def normalise(values, method):
    if not values or method == "none":
        return values
    if method == "minmax":
        lo, hi = min(values), max(values)
        if hi == lo:
            return [0.0 for _ in values]
        return [(v - lo) / (hi - lo) for v in values]
    if method == "zscore":
        mu = statistics.fmean(values)
        sd = statistics.pstdev(values) or 1.0
        return [(v - mu) / sd for v in values]
    if method == "pct_change":
        out = [0.0]
        for prev, cur in zip(values, values[1:]):
            out.append((cur - prev) / prev if prev else 0.0)
        return out
    return values


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def build_market(market, start, end):
    feats = by_market(market)
    series = {}
    status = {}
    for f in feats:
        pts, src = fetch_series(f, start, end)
        series[f.name] = pts
        status[f.name] = src

    # union of dates across features -> one row per date
    dates = sorted({d for pts in series.values() for d, _ in pts})

    # forward-fill each feature onto the date grid
    grid = {}
    for f in feats:
        pts = sorted(series[f.name])
        filled, last = [], None
        j = 0
        for d in dates:
            while j < len(pts) and pts[j][0] <= d:
                last = pts[j][1]
                j += 1
            filled.append(last if last is not None else 0.0)
        grid[f.name] = normalise(filled, f.normalise)

    rows = []
    for i, d in enumerate(dates):
        row = {"date": d.isoformat(), "market": market}
        for f in feats:
            row[f.name] = round(grid[f.name][i], 6)
        row["source_status"] = ",".join(
            f"{k}={v}" for k, v in status.items() if v != "live"
        ) or "all_live"
        rows.append(row)
    return rows, [f.name for f in feats]


def write_csv(rows, columns, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["date", "market", *columns, "source_status"])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Extract + format commodity model inputs")
    ap.add_argument("--market", choices=MARKETS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    markets = MARKETS if args.all else (args.market,)
    if not markets or markets == (None,):
        ap.error("pass --market or --all")

    outdir = Path(args.out)
    for m in markets:
        rows, cols = build_market(m, start, end)
        path = outdir / f"{m}_features.csv"
        write_csv(rows, cols, path)
        print(f"{m}: {len(rows)} rows x {len(cols)} features -> {path}")


if __name__ == "__main__":
    main()
