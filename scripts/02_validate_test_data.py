
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

price_file = RAW / "elering_price_test.csv"
weather_file = RAW / "open_meteo_weather_test.csv"

print("=" * 60)
print("BALTIC POWER PRICE COMPASS - DATA QUALITY AUDIT")
print("=" * 60)

# Load data
prices = pd.read_csv(price_file)
weather = pd.read_csv(weather_file)

prices["ts_utc"] = pd.to_datetime(prices["ts_utc"], utc=True)
weather["ts_utc"] = pd.to_datetime(weather["ts_utc"], utc=True)

# Required columns
required_price = {
    "timestamp", "ts_utc", "zone", "price_eur_mwh"
}
required_weather = {
    "ts_utc", "temperature_2m", "wind_speed_10m",
    "shortwave_radiation", "cloud_cover"
}

assert required_price.issubset(prices.columns)
assert required_weather.issubset(weather.columns)

# Electricity checks
print("\n1. ELECTRICITY DATA")

print("Total records:", len(prices))
print("Countries:", sorted(prices["zone"].unique()))
print("Date range:", prices["ts_utc"].min(), "to", prices["ts_utc"].max())

print("\nRecords by country:")
print(prices.groupby("zone").size())

print("\nMissing values:")
print(prices.isna().sum())

print("\nDuplicate country-timestamp records:",
      prices.duplicated(["zone", "ts_utc"]).sum())

print("\nInterval distribution:")
for zone, group in prices.groupby("zone"):
    intervals = group["ts_utc"].sort_values().diff().dropna()
    print(f"{zone}:")
    print(intervals.value_counts().head(3))

# Weather checks
print("\n2. WEATHER DATA")

print("Total records:", len(weather))
print("Date range:", weather["ts_utc"].min(), "to", weather["ts_utc"].max())

print("\nMissing values:")
print(weather.isna().sum())

print("\nDuplicate timestamps:", weather["ts_utc"].duplicated().sum())

weather_intervals = weather["ts_utc"].sort_values().diff().dropna()
print("\nWeather interval distribution:")
print(weather_intervals.value_counts().head())

# Final checks
print("\n3. FINAL CHECKS")

checks = {
    "All three electricity markets present":
        set(prices["zone"].unique()) == {"LV", "LT", "EE"},

    "No missing electricity prices":
        prices["price_eur_mwh"].notna().all(),

    "No duplicate electricity records":
        not prices.duplicated(["zone", "ts_utc"]).any(),

    "No missing weather values":
        weather[list(required_weather - {"ts_utc"})].notna().all().all(),

    "No duplicate weather timestamps":
        not weather["ts_utc"].duplicated().any(),

    "Electricity timestamps are UTC":
        prices["ts_utc"].dt.tz is not None,

    "Weather timestamps are UTC":
        weather["ts_utc"].dt.tz is not None,
}

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

if all(checks.values()):
    print("\nDATA QUALITY AUDIT: PASSED")
else:
    print("\nDATA QUALITY AUDIT: REVIEW REQUIRED")
    raise SystemExit(1)
