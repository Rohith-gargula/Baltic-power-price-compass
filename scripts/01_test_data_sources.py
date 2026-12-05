
import time
from pathlib import Path

import pandas as pd
import requests

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "BalticPowerPriceCompass/1.0"
})

# --------------------------------------------------
# API REQUEST WITH RETRIES
# --------------------------------------------------

def get_json(url, params=None, retries=3):
    for attempt in range(1, retries + 1):
        try:
            response = SESSION.get(
                url,
                params=params,
                timeout=45
            )
            response.raise_for_status()
            return response.json()

        except requests.RequestException as error:
            print(f"Attempt {attempt}/{retries} failed: {error}")

            if attempt == retries:
                raise

            time.sleep(3)


# --------------------------------------------------
# 1. ELERING ELECTRICITY PRICE API
# --------------------------------------------------

def test_elering():

    print("\n========== ELERING API TEST ==========")

    url = "https://dashboard.elering.ee/api/nps/price"

    end_time = pd.Timestamp.now(tz="UTC")
    start_time = end_time - pd.Timedelta(days=4)

    params = {
        "start": start_time.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "end": end_time.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    }

    payload = get_json(url, params=params)

    if "data" not in payload:
        raise ValueError("Unexpected Elering API response.")

    frames = []

    for zone in ["lv", "lt", "ee"]:

        records = payload["data"].get(zone, [])

        if not records:
            print(f"WARNING: No records returned for {zone.upper()}")
            continue

        zone_df = pd.DataFrame(records)

        if not {"timestamp", "price"}.issubset(zone_df.columns):
            raise ValueError(f"Unexpected columns for zone {zone}")

        zone_df["zone"] = zone.upper()
        zone_df["ts_utc"] = pd.to_datetime(
            zone_df["timestamp"],
            unit="s",
            utc=True
        )

        zone_df["price_eur_mwh"] = pd.to_numeric(
            zone_df["price"],
            errors="coerce"
        )

        frames.append(
            zone_df[["timestamp", "ts_utc", "zone", "price_eur_mwh"]]
        )

    if not frames:
        raise ValueError("No electricity price records were returned.")

    prices = pd.concat(frames, ignore_index=True)

    prices = (
        prices.dropna(subset=["price_eur_mwh"])
        .drop_duplicates(subset=["ts_utc", "zone"])
        .sort_values(["ts_utc", "zone"])
        .reset_index(drop=True)
    )

    output_file = RAW_DATA_DIR / "elering_price_test.csv"
    prices.to_csv(output_file, index=False)

    print("\nRecords by country:")
    print(prices.groupby("zone").size())

    print("\nPrice summary (EUR/MWh):")
    print(prices.groupby("zone")["price_eur_mwh"].describe())

    print("\nInterval distribution for Latvia:")
    latvia = prices[prices["zone"] == "LV"].copy()

    if len(latvia) > 1:
        print(
            latvia["ts_utc"]
            .sort_values()
            .diff()
            .value_counts()
            .head()
        )

    print(f"\nSaved: {output_file}")
    print("ELERING API TEST: PASSED")

    return prices


# --------------------------------------------------
# 2. OPEN-METEO HISTORICAL WEATHER API
# --------------------------------------------------

def test_open_meteo():

    print("\n========== OPEN-METEO API TEST ==========")

    url = "https://archive-api.open-meteo.com/v1/archive"

    # Use a completed historical period to avoid incomplete
    # or unavailable same-day archive data.
    end_date = (
        pd.Timestamp.now(tz="UTC").date()
        - pd.Timedelta(days=8)
    )

    start_date = end_date - pd.Timedelta(days=3)

    params = {
        "latitude": 56.95,
        "longitude": 24.11,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "hourly": (
            "temperature_2m,"
            "wind_speed_10m,"
            "shortwave_radiation,"
            "cloud_cover"
        ),
        "timezone": "UTC"
    }

    payload = get_json(url, params=params)

    if "hourly" not in payload:
        raise ValueError("Unexpected Open-Meteo API response.")

    weather = pd.DataFrame(payload["hourly"])

    weather["ts_utc"] = pd.to_datetime(
        weather["time"],
        utc=True
    )

    weather = weather.drop(columns=["time"])

    output_file = RAW_DATA_DIR / "open_meteo_weather_test.csv"
    weather.to_csv(output_file, index=False)

    print("\nWeather data preview:")
    print(weather.head())

    print("\nWeather data information:")
    print(weather.info())

    print(f"\nSaved: {output_file}")
    print("OPEN-METEO API TEST: PASSED")

    return weather


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("BALTIC POWER PRICE COMPASS")
    print("DATA SOURCE VALIDATION")
    print("=" * 50)

    try:
        electricity = test_elering()
        weather = test_open_meteo()

        print("\n========== FINAL VALIDATION ==========")
        print(f"Electricity records: {len(electricity):,}")
        print(f"Weather records: {len(weather):,}")

        print("\nALL DATA SOURCE TESTS COMPLETED SUCCESSFULLY.")

    except Exception as error:
        print("\nDATA SOURCE VALIDATION FAILED.")
        print(f"Error: {error}")
        raise
