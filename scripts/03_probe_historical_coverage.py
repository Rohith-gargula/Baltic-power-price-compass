
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "BalticPowerPriceCompass/1.0"
})

PROBE_DATES = [
    "2023-12-05",
    "2025-06-01",
    "2026-11-01",
]

ZONES = ["lv", "lt", "ee"]


def get_json(url, params):
    response = SESSION.get(url, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()

    if payload.get("success") is False:
        raise ValueError(f"API failure: {payload}")

    return payload


# --------------------------------------------------
# ELERING: TEST EACH PERIOD SEPARATELY
# --------------------------------------------------

def test_elering():

    print("\n========== ELERING HISTORY ==========")

    url = "https://dashboard.elering.ee/api/nps/price"

    all_frames = []

    for date in PROBE_DATES:

        start = pd.Timestamp(date, tz="UTC")
        end = start + pd.Timedelta(days=7) - pd.Timedelta(seconds=1)

        params = {
            "start": start.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "end": end.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        }

        print(f"\nPeriod: {date} to {end.date()}")

        payload = get_json(url, params)

        if "data" not in payload:
            raise ValueError("Unexpected Elering response")

        for zone in ZONES:

            records = payload["data"].get(zone, [])

            df = pd.DataFrame(records)

            if df.empty:
                print(f"{zone.upper()}: NO DATA")
                continue

            df["ts_utc"] = pd.to_datetime(
                df["timestamp"], unit="s", utc=True
            )

            df["zone"] = zone.upper()
            df["probe_date"] = date

            df["price_eur_mwh"] = pd.to_numeric(
                df["price"], errors="coerce"
            )

            df = df.dropna(subset=["price_eur_mwh"])

            df = df[
                ["timestamp", "ts_utc", "zone",
                 "price_eur_mwh", "probe_date"]
            ]

            df = df.drop_duplicates(
                subset=["zone", "ts_utc"]
            ).sort_values("ts_utc")

            all_frames.append(df)

            intervals = df["ts_utc"].diff().dropna()

            print(f"\n{zone.upper()}: {len(df)} records")

            if not intervals.empty:
                print("Interval distribution:")
                print(intervals.value_counts().head(3))

    if not all_frames:
        raise ValueError("No electricity history found")

    combined = pd.concat(all_frames, ignore_index=True)

    output = RAW / "elering_history_probe.csv"
    combined.to_csv(output, index=False)

    print("\nTotal probe records:", len(combined))
    print("Saved:", output)


# --------------------------------------------------
# OPEN-METEO: USE ERA5
# --------------------------------------------------

def test_open_meteo():

    print("\n========== OPEN-METEO ERA5 HISTORY ==========")

    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": 56.95,
        "longitude": 24.11,
        "start_date": "2023-12-05",
        "end_date": "2023-12-11",
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "wind_speed_10m,"
            "shortwave_radiation,"
            "cloud_cover"
        ),
        "models": "era5",
        "timezone": "UTC",
        "timeformat": "unixtime",
        "wind_speed_unit": "ms",
    }

    payload = get_json(url, params)

    if "hourly" not in payload:
        raise ValueError("Unexpected Open-Meteo response")

    weather = pd.DataFrame(payload["hourly"])

    weather["ts_utc"] = pd.to_datetime(
        weather.pop("time"), unit="s", utc=True
    )

    variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "shortwave_radiation",
        "cloud_cover",
    ]

    print("\nWeather records:", len(weather))

    print("\nMissing values:")
    print(weather[variables].isna().sum())

    print("\nWeather preview:")
    print(weather.head())

    output = RAW / "open_meteo_history_probe.csv"
    weather.to_csv(output, index=False)

    missing = weather[variables].isna().sum()

    if missing.any():
        print("\nWARNING: Some weather variables are missing.")
    else:
        print("\nALL REQUESTED WEATHER VARIABLES AVAILABLE.")

    print("Saved:", output)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("BALTIC POWER PRICE COMPASS")
    print("CORRECTED HISTORICAL COVERAGE PROBE")
    print("=" * 60)

    test_elering()
    test_open_meteo()

    print("\nHISTORICAL COVERAGE TEST COMPLETED.")
