"""Feature registry: every model input parameter, its unit, frequency and source.

Each entry is one column in the model-ready output. `kind` says how the
extractor should treat it:
  - "price"    : observed market price (target or lag feature)
  - "supply"   : supply-side quantity / capacity signal
  - "demand"   : demand-side quantity signal
  - "weather"  : meteorological observation
  - "satellite": remote-sensing index
  - "derived"  : computed from other columns
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Feature:
    name: str
    market: str
    kind: str
    unit: str
    frequency: str
    source: str
    normalise: str = "none"          # none | zscore | minmax | pct_change
    lag_days: int = 0
    notes: str = ""
    aliases: tuple = field(default_factory=tuple)


FEATURES = [
    # ---------------- Lithium ----------------
    Feature("li_carbonate_spot", "lithium", "price", "RMB/t", "daily",
            "GFEX / SMM", "pct_change", 0, "Battery-grade lithium carbonate spot"),
    Feature("li_spodumene_sc6", "lithium", "price", "USD/t", "daily",
            "Benchmark / Fastmarkets", "pct_change", 0, "SC6 concentrate CIF China"),
    Feature("li_hydroxide", "lithium", "price", "RMB/t", "daily",
            "SMM", "pct_change", 0, "Battery-grade lithium hydroxide"),
    Feature("li_supply_delta", "lithium", "supply", "kt LCE/yr", "event",
            "company announcements", "none", 0, "Restarts minus closures"),
    Feature("li_cn_inventory", "lithium", "supply", "t", "weekly",
            "Mysteel", "zscore", 0, "Chinese carbonate stocks, 207-sample panel"),
    Feature("li_ev_sales_growth", "lithium", "demand", "% YoY", "monthly",
            "CAAM / IEA", "none", 0, "EV sales growth"),
    Feature("li_bess_deployments", "lithium", "demand", "GWh", "quarterly",
            "BNEF", "pct_change", 0, "Battery energy storage deployments"),
    Feature("li_converter_cost", "lithium", "supply", "RMB/t", "monthly",
            "SMM", "none", 0, "Converter cash cost, price floor"),

    # ---------------- Aluminium ----------------
    Feature("al_bauxite_dust", "aluminium", "satellite", "index 0-1", "daily",
            "Copernicus", "minmax", 0, "Bauxite mining dust cloud index"),
    Feature("al_bauxite_storage", "aluminium", "satellite", "index", "weekly",
            "Copernicus", "minmax", 0, "Bauxite storage volume from imagery"),
    Feature("al_plant_co2_flux", "aluminium", "satellite", "ppm", "daily",
            "Sentinel-5P", "zscore", 0, "CO2 + waste chemical flux at plants"),
    Feature("al_transport_share", "aluminium", "demand", "%", "annual",
            "doc baseline", "none", 0, "Transport sector demand share (22.9%)"),
    Feature("al_ev_mass_share", "aluminium", "demand", "% kerb mass", "annual",
            "doc baseline", "none", 0, "Aluminium share of EV mass (10-15%)"),
    Feature("al_megacasting_growth", "aluminium", "demand", "%", "annual",
            "doc baseline", "none", 0, "Megacasting demand growth (46.2%)"),
    Feature("al_model_weight", "aluminium", "demand", "kg", "per model",
            "OEM data", "zscore", 0, "New car model weights"),

    # ---------------- Wheat ----------------
    Feature("wh_weather_index", "wheat", "weather", "index 0-1", "daily",
            "Met Office DataHub", "minmax", 0, "Geographically weighted weather index"),
    Feature("wh_rainfall", "wheat", "weather", "mm", "daily",
            "Met Office DataHub", "zscore", 0, "Rainfall, planting/harvest windows"),
    Feature("wh_temp_deviation", "wheat", "weather", "degC", "daily",
            "Met Office DataHub", "zscore", 0, "Temp vs 30-yr mean"),
    Feature("wh_frost_days", "wheat", "weather", "count", "daily",
            "Met Office DataHub", "none", 0, "Frost days"),
    Feature("wh_drought_days", "wheat", "weather", "days", "daily",
            "Met Office DataHub", "none", 0, "Drought duration"),
    Feature("wh_gdd", "wheat", "weather", "GDD", "daily",
            "Met Office DataHub", "none", 0, "Accumulated growing degree days"),
    Feature("wh_ndvi_anomaly", "wheat", "satellite", "% change", "weekly",
            "Copernicus", "pct_change", 0, "NDVI vs historical average"),
    Feature("wh_affected_acreage", "wheat", "satellite", "ha", "weekly",
            "Copernicus", "none", 0, "Affected acreage"),
    Feature("wh_soil_moisture", "wheat", "satellite", "index", "daily",
            "Copernicus", "minmax", 0, "Soil moisture index"),
]

MARKETS = ("lithium", "aluminium", "wheat")


def by_market(market: str):
    return [f for f in FEATURES if f.market == market]


def names(market: str | None = None):
    return [f.name for f in (by_market(market) if market else FEATURES)]
