"""Paths and shared settings for the whole project.

Every notebook imports from this file, so paths are never hardcoded twice.
Paths are resolved relative to the repository root, which makes the code
portable across machines.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_EXT = ROOT / "data" / "external"
DATA_PROC = ROOT / "data" / "processed"

MODELS_DIR = ROOT / "models"
MODELS_CLASSICAL = MODELS_DIR / "classical"
MODELS_DL = MODELS_DIR / "dl"

RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PRED_DIR = RESULTS_DIR / "predictions"
PARAMS_DIR = RESULTS_DIR / "params"
STATS_DIR = RESULTS_DIR / "stats"
XAI_DIR = RESULTS_DIR / "xai"
LOGS_DIR = RESULTS_DIR / "logs"

FIG_DIR = ROOT / "figures"
FIG_EDA = FIG_DIR / "eda"
FIG_CLASSICAL = FIG_DIR / "classical"
FIG_DL = FIG_DIR / "dl"
FIG_XAI = FIG_DIR / "xai"
FIG_STATS = FIG_DIR / "stats"

TABLES_DIR = ROOT / "tables"

for _d in [DATA_PROC, MODELS_CLASSICAL, MODELS_DL, METRICS_DIR, PRED_DIR,
           PARAMS_DIR, STATS_DIR, XAI_DIR, LOGS_DIR, FIG_EDA, FIG_CLASSICAL,
           FIG_DL, FIG_XAI, FIG_STATS, TABLES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# Input files
RAW_CSV = DATA_RAW / "pgcb_V1_raw.csv"
WEATHER_CSV = DATA_EXT / "weather_open_meteo_hourly.csv"

# Files written by 01_data_preparation
CLEAN_CSV = DATA_PROC / "pgcb_clean_hourly.csv"
FEATURES_CSV = DATA_PROC / "pgcb_features.csv"
PREP_PKL = DATA_PROC / "prep.pkl"

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------
SEED = 42
TARGET = "demand_mw"
DATE_COL = "datetime"
LOOKBACK = 168  # hours of history seen by the deep learning models

# Split v2: train 2015 to 2023, validation 2024 H1, test 2024 H2 onwards
TRAIN_END = "2023-12-31 23:00:00"
VAL_START = "2024-01-01 00:00:00"
VAL_END = "2024-06-30 23:00:00"
TEST_START = "2024-07-01 00:00:00"

# Years with heavy load shedding (used for stratified reporting)
CRISIS_YEARS = [2022, 2023, 2024, 2025]

# ---------------------------------------------------------------------------
# Model inputs (all causal: nothing measured at hour t except calendar/weather)
# ---------------------------------------------------------------------------
LAG_FEATURES = ["demand_lag_1h", "demand_lag_2h", "demand_lag_3h",
                "demand_lag_24h", "demand_lag_48h", "demand_lag_168h"]
ROLL_FEATURES = ["demand_roll_mean_24h", "demand_roll_std_24h",
                 "demand_roll_mean_168h"]
CALENDAR_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                     "month_sin", "month_cos", "is_weekend", "is_holiday",
                     "is_ramadan"]
WEATHER_FEATURES = ["temp_c", "humidity_pct", "heat_index_c"]
SUPPLY_FEATURES = ["gas_lag1h", "liquid_fuel_lag1h", "coal_total_lag1h",
                   "hydro_lag1h", "solar_wind_lag1h", "imports_total_lag1h"]
SHEDDING_FEATURES = ["load_shedding_lag1h", "shed_flag_lag1h",
                     "shed_rate_168h"]

FEATURE_COLS = (LAG_FEATURES + ROLL_FEATURES + CALENDAR_FEATURES
                + WEATHER_FEATURES + SUPPLY_FEATURES + SHEDDING_FEATURES)
N_FEATURES = len(FEATURE_COLS)  # 30

FEATURE_GROUPS = {
    "Demand lags": LAG_FEATURES,
    "Rolling demand": ROLL_FEATURES,
    "Calendar": CALENDAR_FEATURES,
    "Weather": WEATHER_FEATURES,
    "Supply mix": SUPPLY_FEATURES,
    "Load shedding": SHEDDING_FEATURES,
}
