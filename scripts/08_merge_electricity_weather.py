
from pathlib import Path
import pandas as pd

# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

ELECTRICITY_FILE = (
    ROOT / "data" / "processed" / "electricity_hourly_all_zones.csv"
)

WEATHER_FILE = (
    ROOT / "data" / "processed" / "weather_riga_hourly.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "energy_weather_hourly.csv"
)

MISSINGNESS_FILE = (
    ROOT / "data" / "processed" / "energy_weather_missingness.csv"
)

AUDIT_FILE = (
    ROOT / "data" / "processed" / "energy_weather_merge_audit.csv"
)

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "shortwave_radiation",
    "cloud_cover"
]

print("\n========== STEP 10: ELECTRICITY + WEATHER MERGE ==========")

# ============================================================
# 2. LOAD DATA
# ============================================================

electricity = pd.read_csv(ELECTRICITY_FILE)
weather = pd.read_csv(WEATHER_FILE)

electricity["ts_utc"] = pd.to_datetime(
    electricity["ts_utc"], utc=True
)

weather["ts_utc"] = pd.to_datetime(
    weather["ts_utc"], utc=True
)

electricity["zone"] = (
    electricity["zone"].astype(str).str.upper().str.strip()
)

print("\nElectricity shape:", electricity.shape)
print("Weather shape:", weather.shape)

# ============================================================
# 3. VALIDATE INPUT DATA
# ============================================================

required_electricity = {
    "ts_utc", "zone", "price_eur_mwh",
    "source_resolution", "quarter_hour_count",
    "is_complete_hour"
}

required_weather = {"ts_utc"} | set(WEATHER_VARIABLES)

if not required_electricity.issubset(electricity.columns):
    raise ValueError("Electricity file is missing required columns.")

if not required_weather.issubset(weather.columns):
    raise ValueError("Weather file is missing required columns.")

if electricity.duplicated(["zone", "ts_utc"]).any():
    raise ValueError("Duplicate electricity zone/timestamp records.")

if weather.duplicated(["ts_utc"]).any():
    raise ValueError("Duplicate weather timestamps.")

if electricity["price_eur_mwh"].isna().any():
    raise ValueError("Electricity prices contain missing values.")

# ============================================================
# 4. PREPARE WEATHER DATA
# ============================================================

weather_columns = [
    "ts_utc",
    *WEATHER_VARIABLES,
    "location",
    "latitude_requested",
    "longitude_requested",
    "weather_model"
]

weather_clean = weather[weather_columns].copy()

# Confirm weather timestamps are unique.
if not weather_clean["ts_utc"].is_unique:
    raise ValueError("Weather timestamps must be unique.")

# ============================================================
# 5. LEFT JOIN
# ============================================================

merged = electricity.merge(
    weather_clean,
    on="ts_utc",
    how="left",
    validate="many_to_one",
    indicator=True
)

merged["weather_record_present"] = (
    merged["_merge"] == "both"
)

merged["weather_complete"] = (
    merged[WEATHER_VARIABLES].notna().all(axis=1)
)

merged["weather_status"] = "complete"

merged.loc[
    ~merged["weather_record_present"],
    "weather_status"
] = "no_weather_timestamp"

merged.loc[
    merged["weather_record_present"]
    & ~merged["weather_complete"],
    "weather_status"
] = "weather_measurements_missing"

merged = merged.drop(columns=["_merge"])

# ============================================================
# 6. VALIDATE MERGE PRESERVATION
# ============================================================

if len(merged) != len(electricity):
    raise ValueError(
        "Merge changed electricity row count. Investigate!"
    )

if merged["price_eur_mwh"].isna().any():
    raise ValueError("Electricity prices became missing after merge.")

if merged.duplicated(["zone", "ts_utc"]).any():
    raise ValueError("Duplicate records appeared after merge.")

# ============================================================
# 7. WEATHER MISSINGNESS REPORT
# ============================================================

missingness = (
    merged.groupby(["zone", "weather_status"])
    .agg(
        record_count=("ts_utc", "size"),
        first_timestamp=("ts_utc", "min"),
        last_timestamp=("ts_utc", "max")
    )
    .reset_index()
)

# Missing count for each weather variable by country.
variable_missingness = (
    merged.groupby("zone")[WEATHER_VARIABLES]
    .apply(lambda x: x.isna().sum())
    .reset_index()
)

# Save a detailed daily report.
merged["date_utc"] = merged["ts_utc"].dt.strftime("%Y-%m-%d")

daily_missingness = (
    merged.groupby(["zone", "date_utc"])
    .agg(
        electricity_records=("ts_utc", "size"),
        weather_records_present=("weather_record_present", "sum"),
        weather_complete_records=("weather_complete", "sum")
    )
    .reset_index()
)

daily_missingness["weather_incomplete_records"] = (
    daily_missingness["electricity_records"]
    - daily_missingness["weather_complete_records"]
)

# ============================================================
# 8. CREATE MERGE AUDIT
# ============================================================

audit_records = []

for zone in sorted(merged["zone"].unique()):

    group = merged[merged["zone"] == zone]

    audit_records.append({
        "zone": zone,
        "electricity_records": len(group),
        "weather_records_present": int(
            group["weather_record_present"].sum()
        ),
        "complete_weather_records": int(
            group["weather_complete"].sum()
        ),
        "weather_measurements_missing": int(
            (group["weather_status"] ==
             "weather_measurements_missing").sum()
        ),
        "no_matching_weather_timestamp": int(
            (group["weather_status"] ==
             "no_weather_timestamp").sum()
        ),
        "final_merged_records": len(group),
        "duplicate_records": int(
            group.duplicated(["zone", "ts_utc"]).sum()
        ),
        "missing_electricity_prices": int(
            group["price_eur_mwh"].isna().sum()
        )
    })

audit = pd.DataFrame(audit_records)

# ============================================================
# 9. SAVE OUTPUT FILES
# ============================================================

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

merged.to_csv(OUTPUT_FILE, index=False)
daily_missingness.to_csv(MISSINGNESS_FILE, index=False)
audit.to_csv(AUDIT_FILE, index=False)

# ============================================================
# 10. DISPLAY RESULTS
# ============================================================

print("\n========== MERGE COMPLETED ==========")

print("\nFinal dataset shape:", merged.shape)

print("\nRecords by country:")
print(merged.groupby("zone").size().to_string())

print("\nWeather status by country:")
print(
    merged.groupby(["zone", "weather_status"])
    .size()
    .to_string()
)

print("\nWeather variable missingness:")
print(variable_missingness.to_string(index=False))

print("\nMerge audit:")
print(audit.to_string(index=False))

print("\nOverall weather status:")
print(merged["weather_status"].value_counts().to_string())

print("\nDate coverage:")
print("Electricity:", electricity["ts_utc"].min(),
      "to", electricity["ts_utc"].max())

print("Weather:", weather["ts_utc"].min(),
      "to", weather["ts_utc"].max())

print("\n========== OUTPUT FILES ==========")
print(OUTPUT_FILE)
print(MISSINGNESS_FILE)
print(AUDIT_FILE)

print("\nSTEP 10 FINISHED.")
