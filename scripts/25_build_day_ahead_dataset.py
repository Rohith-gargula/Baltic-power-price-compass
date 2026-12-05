
"""
Script 25: Build a DST-safe day-ahead electricity price forecasting dataset.

Project:
Baltic Power Price Compass

Markets:
Estonia (EE), Latvia (LV), Lithuania (LT)

Source:
data/processed/energy_weather_hourly.csv

Outputs:
data/processed/day_ahead_forecasting_dataset.csv
reports/forecasting/dataset_build_summary.json

Methodology:
- One forecast observation per market and delivery hour.
- Local delivery days correctly support 23, 24 and 25 hours.
- Historical lags use exact elapsed UTC hours.
- All historical features use observations strictly before
  the target delivery day.
- Chronological train/validation/test split by delivery date.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "energy_weather_hourly.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "day_ahead_forecasting_dataset.csv"
)

SUMMARY_FILE = (
    PROJECT_ROOT
    / "reports"
    / "forecasting"
    / "dataset_build_summary.json"
)

TIMEZONE = "Europe/Riga"

ZONES = ["EE", "LT", "LV"]

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

REQUIRED_COLUMNS = [
    "ts_utc",
    "zone",
    "price_eur_mwh",
    "is_complete_hour",
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def convert_complete_flag(series):
    """Convert common boolean representations into boolean values."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    return values.isin(["true", "1", "yes", "y"])


def safe_float(value):
    """Convert a numeric value to a JSON-safe Python float."""

    value = float(value)

    if not np.isfinite(value):
        return None

    return value


# ============================================================
# 3. LOAD AND VALIDATE SOURCE DATA
# ============================================================

print_section("LOADING SOURCE DATA")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)

print("Source shape:", df.shape)
print("Source columns:", list(df.columns))

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["ts_utc"] = pd.to_datetime(
    df["ts_utc"],
    utc=True,
    errors="coerce"
)

df["zone"] = (
    df["zone"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df["price_eur_mwh"] = pd.to_numeric(
    df["price_eur_mwh"],
    errors="coerce"
)

df["is_complete_hour"] = convert_complete_flag(
    df["is_complete_hour"]
)

df = df.dropna(
    subset=[
        "ts_utc",
        "zone",
        "price_eur_mwh",
    ]
).copy()

df = df[
    df["zone"].isin(ZONES)
].copy()

df = df[
    df["is_complete_hour"]
].copy()

df = df.sort_values(
    ["zone", "ts_utc"]
).reset_index(drop=True)

if df.empty:
    raise ValueError(
        "No complete electricity observations remain."
    )

if not np.isfinite(
    df["price_eur_mwh"].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Source prices contain infinite values."
    )

duplicate_count = int(
    df.duplicated(
        subset=["zone", "ts_utc"]
    ).sum()
)

if duplicate_count > 0:
    raise ValueError(
        f"Found {duplicate_count} duplicate market/UTC timestamps."
    )

print("Filtered source observations:", len(df))
print("Markets:", sorted(df["zone"].unique()))
print("Missing prices:", int(df["price_eur_mwh"].isna().sum()))
print("Duplicate market timestamps:", duplicate_count)
print("UTC coverage:", df["ts_utc"].min(), "to", df["ts_utc"].max())


# ============================================================
# 4. CONVERT TO LOCAL DELIVERY TIME
# ============================================================

print_section("CREATING LOCAL DELIVERY CALENDAR")

df["ts_local"] = df["ts_utc"].dt.tz_convert(
    TIMEZONE
)

df["delivery_date"] = (
    df["ts_local"]
    .dt.date
)

df["delivery_hour"] = (
    df["ts_local"]
    .dt.hour
)

df["utc_offset_minutes"] = (
    df["ts_local"]
    .map(
        lambda value: int(
            value.utcoffset().total_seconds() / 60
        )
    )
)

print(
    "Local delivery-date coverage:",
    min(df["delivery_date"]),
    "to",
    max(df["delivery_date"])
)


# ============================================================
# 5. BUILD DAY-AHEAD FORECAST OBSERVATIONS
# ============================================================

print_section("BUILDING DAY-AHEAD FORECAST DATASET")

all_records = []

skipped_incomplete_days = 0
skipped_insufficient_history = 0
skipped_missing_lags = 0

market_day_audit = []

for zone in ZONES:

    print_section(f"PROCESSING MARKET: {zone}")

    market = (
        df[df["zone"] == zone]
        .sort_values("ts_utc")
        .reset_index(drop=True)
    )

    if market.empty:
        warnings.warn(
            f"No observations found for market {zone}."
        )
        continue

    prices = market["price_eur_mwh"].to_numpy(
        dtype=float
    )

    local_dates = market["delivery_date"].to_numpy()

    # Timestamp keys remain timezone-aware UTC timestamps.
    # This avoids ambiguous local-clock hours during DST changes.
    utc_price_lookup = dict(
        zip(
            market["ts_utc"],
            prices
        )
    )

    unique_dates = sorted(
        market["delivery_date"].unique()
    )

    market_records = []

    for delivery_date in unique_dates:

        delivery_day = pd.Timestamp(
            delivery_date
        )

        local_start = delivery_day.tz_localize(
            TIMEZONE
        )

        local_end = (
            delivery_day + pd.Timedelta(days=1)
        ).tz_localize(TIMEZONE)

        # A local delivery day may contain 23, 24 or 25 hours.
        expected_local_hours = pd.date_range(
            start=local_start,
            end=local_end,
            freq="h",
            inclusive="left"
        )

        expected_utc = (
            expected_local_hours.tz_convert("UTC")
        )

        actual_day = market[
            market["delivery_date"] == delivery_date
        ].sort_values("ts_utc")

        actual_timestamps = (
            actual_day["ts_utc"].tolist()
        )

        # Only complete delivery days are retained.
        if actual_timestamps != expected_utc.tolist():

            skipped_incomplete_days += 1

            continue

        # Only information from earlier delivery dates
        # can contribute to the target delivery day.
        history_end = np.searchsorted(
            local_dates,
            delivery_date,
            side="left"
        )

        if history_end < 168:

            skipped_insufficient_history += 1

            continue

        historical_prices = prices[:history_end]

        if len(historical_prices) < 168:

            skipped_insufficient_history += 1

            continue

        # Historical rolling features.
        # These values exclude every observation on the target day.
        last_24 = historical_prices[-24:]
        last_168 = historical_prices[-168:]

        last_known_price = float(
            historical_prices[-1]
        )

        rolling_24_mean = float(
            np.mean(last_24)
        )

        rolling_24_std = float(
            np.std(last_24, ddof=0)
        )

        rolling_24_min = float(
            np.min(last_24)
        )

        rolling_24_max = float(
            np.max(last_24)
        )

        rolling_168_mean = float(
            np.mean(last_168)
        )

        rolling_168_std = float(
            np.std(last_168, ddof=0)
        )

        rolling_168_min = float(
            np.min(last_168)
        )

        rolling_168_max = float(
            np.max(last_168)
        )

        # ----------------------------------------------------
        # Generate one observation per target delivery hour.
        # ----------------------------------------------------

        for target_local in expected_local_hours:

            target_utc = target_local.tz_convert(
                "UTC"
            )

            target_hour = int(
                target_local.hour
            )

            # Exact elapsed UTC-hour lags.
            # These remain unambiguous through DST transitions.
            lag_24_timestamp = (
                target_utc - pd.Timedelta(hours=24)
            )

            lag_168_timestamp = (
                target_utc - pd.Timedelta(hours=168)
            )

            lag_24_value = utc_price_lookup.get(
                lag_24_timestamp
            )

            lag_168_value = utc_price_lookup.get(
                lag_168_timestamp
            )

            if (
                lag_24_value is None
                or lag_168_value is None
            ):

                skipped_missing_lags += 1

                continue

            lag_24 = float(
                lag_24_value
            )

            lag_168 = float(
                lag_168_value
            )

            weekday = int(
                target_local.day_of_week
            )

            month = int(
                target_local.month
            )

            utc_offset = int(
                target_local.utcoffset().total_seconds()
                / 60
            )

            target_match = actual_day.loc[
                actual_day["ts_utc"] == target_utc,
                "price_eur_mwh"
            ]

            if len(target_match) != 1:
                raise ValueError(
                    "Target timestamp does not have exactly one price: "
                    f"{zone}, {target_utc}"
                )

            target_price = float(
                target_match.iloc[0]
            )

            record = {

                # Identifiers and target.
                "delivery_date": str(delivery_date),

                "target_timestamp_utc": (
                    target_utc.isoformat()
                ),

                "target_timestamp_local": (
                    target_local.isoformat()
                ),

                "zone": zone,

                "target_price_eur_mwh": target_price,

                # Historical lag features.
                "last_known_price": last_known_price,

                "lag_24_hours_ago": lag_24,

                "lag_168_hours_ago": lag_168,

                # Historical rolling statistics.
                "rolling_24_mean": rolling_24_mean,

                "rolling_24_std": rolling_24_std,

                "rolling_24_min": rolling_24_min,

                "rolling_24_max": rolling_24_max,

                "rolling_168_mean": rolling_168_mean,

                "rolling_168_std": rolling_168_std,

                "rolling_168_min": rolling_168_min,

                "rolling_168_max": rolling_168_max,

                # Calendar features.
                "hour": target_hour,

                "day_of_week": weekday,

                "month": month,

                "is_weekend": int(
                    weekday >= 5
                ),

                "hour_sin": float(
                    np.sin(
                        2 * np.pi * target_hour / 24
                    )
                ),

                "hour_cos": float(
                    np.cos(
                        2 * np.pi * target_hour / 24
                    )
                ),

                "weekday_sin": float(
                    np.sin(
                        2 * np.pi * weekday / 7
                    )
                ),

                "weekday_cos": float(
                    np.cos(
                        2 * np.pi * weekday / 7
                    )
                ),

                "month_sin": float(
                    np.sin(
                        2 * np.pi * (month - 1) / 12
                    )
                ),

                "month_cos": float(
                    np.cos(
                        2 * np.pi * (month - 1) / 12
                    )
                ),

                "utc_offset_minutes": utc_offset,

                # Benchmark predictions.
                "baseline_persistence": last_known_price,

                "baseline_seasonal_naive": lag_168,

            }

            market_records.append(record)

    all_records.extend(market_records)

    market_day_audit.append({

        "zone": zone,

        "source_observations": int(
            len(market)
        ),

        "forecast_observations": int(
            len(market_records)
        ),

        "complete_delivery_dates_in_source": int(
            len(unique_dates)
        ),

    })

    print(
        f"Market {zone} forecast observations:",
        len(market_records)
    )


# ============================================================
# 6. CREATE FINAL DATAFRAME
# ============================================================

print_section("CREATING FINAL DATASET")

if not all_records:
    raise ValueError(
        "No forecasting records were created."
    )

forecast_df = pd.DataFrame(
    all_records
)

forecast_df = forecast_df.sort_values(
    [
        "delivery_date",
        "zone",
        "target_timestamp_utc",
    ]
).reset_index(drop=True)

print("Dataset shape:", forecast_df.shape)

print(
    "Unique delivery dates:",
    forecast_df["delivery_date"].nunique()
)

print(
    "Markets:",
    sorted(forecast_df["zone"].unique())
)


# ============================================================
# 7. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print_section("CHRONOLOGICAL DATA SPLIT")

unique_delivery_dates = sorted(
    forecast_df["delivery_date"].unique()
)

number_of_dates = len(
    unique_delivery_dates
)

train_end = int(
    number_of_dates * TRAIN_RATIO
)

validation_end = int(
    number_of_dates
    * (TRAIN_RATIO + VALIDATION_RATIO)
)

train_dates = set(
    unique_delivery_dates[:train_end]
)

validation_dates = set(
    unique_delivery_dates[
        train_end:validation_end
    ]
)

test_dates = set(
    unique_delivery_dates[
        validation_end:
    ]
)

forecast_df["dataset_split"] = (
    forecast_df["delivery_date"].map(
        lambda value:
            "train" if value in train_dates
            else "validation" if value in validation_dates
            else "test"
    )
)

split_summary = {}

for split_name in [
    "train",
    "validation",
    "test",
]:

    split_df = forecast_df[
        forecast_df["dataset_split"] == split_name
    ]

    split_summary[split_name] = {

        "observations": int(
            len(split_df)
        ),

        "delivery_dates": int(
            split_df["delivery_date"].nunique()
        ),

        "markets": sorted(
            split_df["zone"].unique().tolist()
        ),

        "start_date": (
            split_df["delivery_date"].min()
            if not split_df.empty else None
        ),

        "end_date": (
            split_df["delivery_date"].max()
            if not split_df.empty else None
        ),

        "target_mean": safe_float(
            split_df["target_price_eur_mwh"].mean()
        ),

        "target_min": safe_float(
            split_df["target_price_eur_mwh"].min()
        ),

        "target_max": safe_float(
            split_df["target_price_eur_mwh"].max()
        ),

    }

    print(
        f"\n{split_name.upper()}:",
        split_summary[split_name]
    )


# ============================================================
# 8. DATA QUALITY AND LEAKAGE CHECKS
# ============================================================

print_section("DATA QUALITY AND LEAKAGE CHECKS")

feature_columns = [

    "last_known_price",

    "lag_24_hours_ago",

    "lag_168_hours_ago",

    "rolling_24_mean",

    "rolling_24_std",

    "rolling_24_min",

    "rolling_24_max",

    "rolling_168_mean",

    "rolling_168_std",

    "rolling_168_min",

    "rolling_168_max",

    "hour",

    "day_of_week",

    "month",

    "is_weekend",

    "hour_sin",

    "hour_cos",

    "weekday_sin",

    "weekday_cos",

    "month_sin",

    "month_cos",

    "utc_offset_minutes",

]

missing_features = (
    forecast_df[feature_columns]
    .isna()
    .sum()
)

missing_feature_count = int(
    missing_features.sum()
)

infinite_feature_count = int(
    np.isinf(
        forecast_df[feature_columns].to_numpy(
            dtype=float
        )
    ).sum()
)

duplicate_target_count = int(
    forecast_df.duplicated(
        subset=[
            "zone",
            "target_timestamp_utc",
        ]
    ).sum()
)

baseline_persistence_matches = bool(
    np.allclose(
        forecast_df["baseline_persistence"],
        forecast_df["last_known_price"]
    )
)

baseline_168_matches = bool(
    np.allclose(
        forecast_df["baseline_seasonal_naive"],
        forecast_df["lag_168_hours_ago"]
    )
)

split_order_valid = (
    forecast_df.loc[
        forecast_df["dataset_split"] == "train",
        "delivery_date"
    ].max()
    <
    forecast_df.loc[
        forecast_df["dataset_split"] == "validation",
        "delivery_date"
    ].min()
    and
    forecast_df.loc[
        forecast_df["dataset_split"] == "validation",
        "delivery_date"
    ].max()
    <
    forecast_df.loc[
        forecast_df["dataset_split"] == "test",
        "delivery_date"
    ].min()
)

print(
    "Missing feature values:",
    missing_feature_count
)

print(
    "Infinite feature values:",
    infinite_feature_count
)

print(
    "Duplicate zone/UTC target timestamps:",
    duplicate_target_count
)

print(
    "Persistence baseline matches last known price:",
    baseline_persistence_matches
)

print(
    "168-hour baseline matches 168-hour lag:",
    baseline_168_matches
)

print(
    "Chronological split order valid:",
    split_order_valid
)

if missing_feature_count > 0:
    print("\nMissing feature details:")
    print(
        missing_features[
            missing_features > 0
        ]
    )

if missing_feature_count > 0:
    raise ValueError(
        "Missing values remain in forecasting features."
    )

if infinite_feature_count > 0:
    raise ValueError(
        "Infinite values remain in forecasting features."
    )

if duplicate_target_count > 0:
    raise ValueError(
        "Duplicate market/target timestamps detected."
    )

if not baseline_persistence_matches:
    raise ValueError(
        "Persistence baseline validation failed."
    )

if not baseline_168_matches:
    raise ValueError(
        "168-hour baseline validation failed."
    )

if not split_order_valid:
    raise ValueError(
        "Chronological split validation failed."
    )

if (
    len(train_dates) == 0
    or len(validation_dates) == 0
    or len(test_dates) == 0
):
    raise ValueError(
        "One or more chronological splits are empty."
    )


# ============================================================
# 9. DELIVERY-DAY LENGTH AUDIT
# ============================================================

print_section("DAYLIGHT-SAVING-TIME DELIVERY-DAY AUDIT")

forecast_df["delivery_day_hours"] = (
    forecast_df.groupby(
        ["zone", "delivery_date"]
    )["target_timestamp_utc"]
    .transform("count")
)

delivery_day_summary = (
    forecast_df.groupby(
        ["zone", "delivery_day_hours"]
    )
    .size()
    .reset_index(name="observations")
)

print(
    delivery_day_summary.to_string(
        index=False
    )
)

# Each complete delivery day should have 23, 24 or 25 observations.
invalid_day_lengths = forecast_df[
    ~forecast_df["delivery_day_hours"].isin(
        [23, 24, 25]
    )
]

if not invalid_day_lengths.empty:
    raise ValueError(
        "Unexpected delivery-day length detected."
    )

# Remove the audit-only column from the modelling dataset.
forecast_df = forecast_df.drop(
    columns=["delivery_day_hours"]
)


# ============================================================
# 10. SAVE DATASET
# ============================================================

print_section("SAVING FORECASTING DATASET")

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

SUMMARY_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

forecast_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Dataset saved:", OUTPUT_FILE)
print("Dataset size (bytes):", OUTPUT_FILE.stat().st_size)


# ============================================================
# 11. SAVE REPRODUCIBILITY SUMMARY
# ============================================================

summary = {

    "project": "Baltic Power Price Compass",

    "task": "Day-ahead electricity price forecasting",

    "timezone": TIMEZONE,

    "markets": sorted(
        forecast_df["zone"].unique().tolist()
    ),

    "source_file": str(
        INPUT_FILE.relative_to(PROJECT_ROOT)
    ),

    "output_file": str(
        OUTPUT_FILE.relative_to(PROJECT_ROOT)
    ),

    "source_observations": int(
        len(df)
    ),

    "forecast_observations": int(
        len(forecast_df)
    ),

    "forecast_dataset_columns": int(
        len(forecast_df.columns)
    ),

    "unique_delivery_dates": int(
        forecast_df["delivery_date"].nunique()
    ),

    "date_range": {

        "start": forecast_df["delivery_date"].min(),

        "end": forecast_df["delivery_date"].max(),

    },

    "market_summary": market_day_audit,

    "feature_columns": feature_columns,

    "baseline_columns": [

        "baseline_persistence",

        "baseline_seasonal_naive",

    ],

    "lag_definition": {

        "lag_24_hours_ago": (
            "Price exactly 24 elapsed UTC hours before target timestamp."
        ),

        "lag_168_hours_ago": (
            "Price exactly 168 elapsed UTC hours before target timestamp."
        ),

    },

    "rolling_feature_definition": (
        "Rolling statistics are calculated from the latest "
        "24 or 168 observations strictly before the target "
        "delivery date."
    ),

    "target_definition": (
        "Electricity price in EUR/MWh for the target local delivery hour."
    ),

    "split_ratios": {

        "train": TRAIN_RATIO,

        "validation": VALIDATION_RATIO,

        "test": TEST_RATIO,

    },

    "split_summary": split_summary,

    "data_quality": {

        "missing_feature_values": missing_feature_count,

        "infinite_feature_values": infinite_feature_count,

        "duplicate_market_target_timestamps": duplicate_target_count,

        "persistence_baseline_valid": baseline_persistence_matches,

        "168_hour_baseline_valid": baseline_168_matches,

        "chronological_split_valid": split_order_valid,

    },

    "delivery_day_hours": (
        delivery_day_summary.to_dict(
            orient="records"
        )
    ),

    "skipped_market_days": {

        "incomplete_days": skipped_incomplete_days,

        "insufficient_history_days": skipped_insufficient_history,

    },

    "skipped_target_hours_due_to_missing_lags": (
        skipped_missing_lags
    ),

    "weather_features_used": False,

    "notes": [

        "Negative electricity prices are retained.",

        "Only complete local delivery days are included.",

        "DST transition days may contain 23 or 25 hours.",

        "UTC timestamps are used to identify lag observations.",

        "The model dataset excludes future weather observations.",

        "The chronological split is based on delivery dates.",

        "The 168-hour benchmark is an elapsed-hour weekly-naive baseline.",

    ],

}

with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Summary saved:", SUMMARY_FILE)


# ============================================================
# 12. FINAL REPORT
# ============================================================

print_section("FINAL DATASET BUILD REPORT")

print("Source observations:", len(df))

print("Forecast observations:", len(forecast_df))

print(
    "Unique delivery dates:",
    forecast_df["delivery_date"].nunique()
)

print(
    "Markets:",
    sorted(forecast_df["zone"].unique())
)

print("\nObservations per market:")

print(
    forecast_df.groupby("zone").size().to_string()
)

print("\nChronological split:")

for split_name, values in split_summary.items():

    print(
        split_name.upper(),
        "| observations:",
        values["observations"],
        "| dates:",
        values["delivery_dates"],
        "| range:",
        values["start_date"],
        "to",
        values["end_date"]
    )

print("\nSkipped incomplete market-days:", skipped_incomplete_days)

print(
    "Skipped insufficient-history market-days:",
    skipped_insufficient_history
)

print(
    "Skipped target hours due to missing UTC lags:",
    skipped_missing_lags
)

print("\nAll dataset validation checks passed.")

print_section("SCRIPT 25 COMPLETED SUCCESSFULLY")
