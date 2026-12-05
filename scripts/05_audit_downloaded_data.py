
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ELECTRICITY_FILE = ROOT / "data" / "processed" / "electricity_all_zones.csv"
WEATHER_FILE = ROOT / "data" / "processed" / "weather_riga_hourly.csv"

print("=" * 65)
print("BALTIC POWER PRICE COMPASS")
print("DOWNLOADED DATA QUALITY AUDIT")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

electricity = pd.read_csv(ELECTRICITY_FILE)
weather = pd.read_csv(WEATHER_FILE)

electricity["ts_utc"] = pd.to_datetime(
    electricity["ts_utc"], utc=True
)

weather["ts_utc"] = pd.to_datetime(
    weather["ts_utc"], utc=True
)

weather_columns = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "shortwave_radiation",
    "cloud_cover",
]

print("\n========== DATASET DIMENSIONS ==========")
print("Electricity:", electricity.shape)
print("Weather:", weather.shape)

# --------------------------------------------------
# 2. ELECTRICITY QUALITY
# --------------------------------------------------

print("\n========== ELECTRICITY QUALITY ==========")

print("\nRecords by zone:")
print(electricity["zone"].value_counts().sort_index())

print("\nDate coverage by zone:")
print(
    electricity.groupby("zone")["ts_utc"]
    .agg(["min", "max"])
)

duplicate_prices = electricity.duplicated(
    subset=["zone", "ts_utc"]
).sum()

print("\nDuplicate zone/timestamp records:", duplicate_prices)

print("\nMissing electricity values:")
print(electricity.isna().sum())

print("\nInterval distribution by zone:")

for zone in sorted(electricity["zone"].unique()):
    data = electricity[
        electricity["zone"] == zone
    ].sort_values("ts_utc")

    intervals = data["ts_utc"].diff().dropna()

    print(f"\n{zone}:")
    print(intervals.value_counts().sort_index())

# --------------------------------------------------
# 3. CHECK INTERVAL TRANSITION
# --------------------------------------------------

print("\n========== INTERVAL TRANSITION ==========")

electricity["month"] = (
    electricity["ts_utc"].dt.strftime("%Y-%m")
)

for month in sorted(electricity["month"].unique()):
    monthly = electricity[
        electricity["month"] == month
    ]

    counts = monthly.groupby("zone").size()

    print(f"{month}: {counts.to_dict()}")

# Inspect September and October 2025 more closely
print("\nSeptember 2025 and October 2025 interval details:")

transition = electricity[
    electricity["ts_utc"].between(
        "2025-09-28",
        "2025-10-03",
        inclusive="left"
    )
]

for zone in sorted(transition["zone"].unique()):
    data = transition[
        transition["zone"] == zone
    ].sort_values("ts_utc")

    print(f"\n{zone}:")
    print(data[["ts_utc", "price_eur_mwh"]].head(12).to_string(index=False))
    print("...")
    print(data[["ts_utc", "price_eur_mwh"]].tail(12).to_string(index=False))

# --------------------------------------------------
# 4. WEATHER MISSING VALUES
# --------------------------------------------------

print("\n========== WEATHER QUALITY ==========")

print("\nWeather date coverage:")
print(weather["ts_utc"].agg(["min", "max"]))

print("\nMissing values by column:")
print(weather[weather_columns].isna().sum())

missing_weather = weather[
    weather[weather_columns].isna().any(axis=1)
].sort_values("ts_utc")

print("\nRows containing missing weather values:")
if missing_weather.empty:
    print("No missing weather rows.")
else:
    print(
        missing_weather[
            ["ts_utc"] + weather_columns
        ].to_string(index=False)
    )

print("\nMissing weather dates:")
if missing_weather.empty:
    print("None")
else:
    print(
        missing_weather["ts_utc"]
        .dt.strftime("%Y-%m-%d")
        .drop_duplicates()
        .to_list()
    )

# --------------------------------------------------
# 5. CHECK MISSING HOURLY WEATHER TIMESTAMPS
# --------------------------------------------------

print("\n========== WEATHER TIMESTAMP COMPLETENESS ==========")

expected_weather_times = pd.date_range(
    start=weather["ts_utc"].min(),
    end=weather["ts_utc"].max(),
    freq="h",
    tz="UTC"
)

actual_weather_times = pd.DatetimeIndex(
    weather["ts_utc"].drop_duplicates()
)

missing_timestamps = expected_weather_times.difference(
    actual_weather_times
)

print("Expected hourly timestamps:", len(expected_weather_times))
print("Actual unique timestamps:", len(actual_weather_times))
print("Missing timestamps:", len(missing_timestamps))

if len(missing_timestamps) > 0:
    print("\nMissing timestamp examples:")
    print(missing_timestamps[:50].to_list())

# --------------------------------------------------
# 6. WEATHER DUPLICATES
# --------------------------------------------------

print("\nWeather duplicate timestamps:",
      weather["ts_utc"].duplicated().sum())

# --------------------------------------------------
# 7. FINAL SUMMARY
# --------------------------------------------------

print("\n========== AUDIT SUMMARY ==========")

checks = {
    "Electricity duplicate records": duplicate_prices == 0,
    "Electricity missing values": not electricity.isna().any().any(),
    "Weather duplicate timestamps": weather["ts_utc"].duplicated().sum() == 0,
    "Weather missing values": not weather[weather_columns].isna().any().any(),
    "Weather timestamp completeness": len(missing_timestamps) == 0,
}

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'CHECK'}: {name}")

print("\nAudit completed.")
