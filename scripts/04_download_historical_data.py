
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
import calendar
import json
import time

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

START_DATE = date(2023, 12, 5)
END_DATE = date(2026, 12, 5)

# ERA5 data is generally published with a delay.
WEATHER_END_DATE = min(
    END_DATE,
    date.today() - timedelta(days=5)
)

LATITUDE = 56.95
LONGITUDE = 24.11

ZONES = ["lv", "lt", "ee"]

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "shortwave_radiation",
    "cloud_cover",
]

ELERING_URL = "https://dashboard.elering.ee/api/nps/price"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"

RAW_ELERING = ROOT / "data" / "raw" / "elering"
RAW_WEATHER = ROOT / "data" / "raw" / "weather"

PROCESSED_ELECTRICITY = (
    ROOT / "data" / "processed" / "electricity_monthly"
)
PROCESSED_WEATHER = (
    ROOT / "data" / "processed" / "weather_monthly"
)

for folder in [
    RAW_ELERING,
    RAW_WEATHER,
    PROCESSED_ELECTRICITY,
    PROCESSED_WEATHER,
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# HTTP SESSION WITH RETRIES
# ============================================================

session = requests.Session()

retry_strategy = Retry(
    total=5,
    connect=5,
    read=5,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
)

adapter = HTTPAdapter(max_retries=retry_strategy)

session.mount("https://", adapter)
session.headers.update({
    "User-Agent": "Baltic-Power-Price-Compass/1.0"
})


# ============================================================
# DATE HELPERS
# ============================================================

def month_periods(start_date, end_date):
    """Return monthly chunks intersecting the requested date range."""

    periods = pd.period_range(
        start=start_date,
        end=end_date,
        freq="M"
    )

    for period in periods:
        month_start = max(
            start_date,
            period.start_time.date()
        )

        month_end = min(
            end_date,
            period.end_time.date()
        )

        yield period.strftime("%Y_%m"), month_start, month_end


def atomic_json_save(data, path):
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)

    temporary_path.replace(path)


def atomic_csv_save(dataframe, path):
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    dataframe.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8"
    )

    temporary_path.replace(path)


# ============================================================
# ELERING ELECTRICITY DATA
# ============================================================

def download_electricity_month(month_name, month_start, month_end):

    json_path = RAW_ELERING / f"elering_{month_name}.json"
    csv_path = (
        PROCESSED_ELECTRICITY
        / f"electricity_{month_name}.csv"
    )

    if json_path.exists() and csv_path.exists():
        print(f"Already downloaded: {month_name}")
        return pd.read_csv(csv_path)

    start_utc = datetime.combine(
        month_start,
        datetime.min.time(),
        tzinfo=timezone.utc
    )

    # End is exclusive for our internal filtering.
    end_exclusive = datetime.combine(
        month_end + timedelta(days=1),
        datetime.min.time(),
        tzinfo=timezone.utc
    )

    end_api = end_exclusive - timedelta(seconds=1)

    params = {
        "start": start_utc.isoformat().replace("+00:00", "Z"),
        "end": end_api.isoformat().replace("+00:00", "Z"),
    }

    print(
        f"Downloading Elering {month_name}: "
        f"{month_start} to {month_end}"
    )

    response = session.get(
        ELERING_URL,
        params=params,
        timeout=90
    )
    response.raise_for_status()

    payload = response.json()

    if not payload.get("success", False):
        raise RuntimeError(
            f"Elering API reported failure for {month_name}"
        )

    if "data" not in payload:
        raise RuntimeError(
            f"Missing data field in Elering response: {month_name}"
        )

    atomic_json_save(payload, json_path)

    rows = []

    for zone in ZONES:
        observations = payload["data"].get(zone, [])

        for item in observations:
            timestamp = item.get("timestamp")
            price = item.get("price")

            if timestamp is None or price is None:
                continue

            rows.append({
                "timestamp": int(timestamp),
                "ts_utc": pd.to_datetime(
                    int(timestamp),
                    unit="s",
                    utc=True
                ),
                "zone": zone.upper(),
                "price_eur_mwh": float(price),
            })

    dataframe = pd.DataFrame(rows)

    if dataframe.empty:
        raise RuntimeError(
            f"No electricity records returned for {month_name}"
        )

    # Keep only the requested date window.
    dataframe = dataframe[
        (dataframe["ts_utc"] >= pd.Timestamp(start_utc))
        & (dataframe["ts_utc"] < pd.Timestamp(end_exclusive))
    ]

    dataframe = dataframe.sort_values(
        ["zone", "ts_utc"]
    ).reset_index(drop=True)

    dataframe["source"] = "Elering"

    atomic_csv_save(dataframe, csv_path)

    print(
        f"  Saved {len(dataframe):,} electricity records"
    )

    return dataframe


# ============================================================
# OPEN-METEO ERA5 WEATHER DATA
# ============================================================

def download_weather_month(month_name, month_start, month_end):

    json_path = RAW_WEATHER / f"era5_riga_{month_name}.json"
    csv_path = (
        PROCESSED_WEATHER
        / f"weather_riga_{month_name}.csv"
    )

    if json_path.exists() and csv_path.exists():
        print(f"Already downloaded: weather {month_name}")
        return pd.read_csv(csv_path)

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": month_start.isoformat(),
        "end_date": month_end.isoformat(),
        "hourly": ",".join(WEATHER_VARIABLES),
        "models": "era5",
        "timezone": "UTC",
        "timeformat": "unixtime",
        "wind_speed_unit": "ms",
    }

    print(
        f"Downloading ERA5 weather {month_name}: "
        f"{month_start} to {month_end}"
    )

    response = session.get(
        WEATHER_URL,
        params=params,
        timeout=120
    )
    response.raise_for_status()

    payload = response.json()

    if payload.get("error"):
        raise RuntimeError(
            f"Open-Meteo error: {payload.get('reason')}"
        )

    if "hourly" not in payload:
        raise RuntimeError(
            f"Missing hourly data for {month_name}"
        )

    atomic_json_save(payload, json_path)

    hourly = payload["hourly"]

    if "time" not in hourly:
        raise RuntimeError(
            f"Missing hourly timestamps for {month_name}"
        )

    dataframe = pd.DataFrame(hourly)

    dataframe["timestamp"] = dataframe["time"].astype("int64")

    dataframe["ts_utc"] = pd.to_datetime(
        dataframe["timestamp"],
        unit="s",
        utc=True
    )

    dataframe = dataframe.drop(columns=["time"])

    dataframe["location"] = "Riga"
    dataframe["latitude_requested"] = LATITUDE
    dataframe["longitude_requested"] = LONGITUDE
    dataframe["weather_model"] = "ERA5"

    dataframe = dataframe.sort_values(
        "ts_utc"
    ).reset_index(drop=True)

    atomic_csv_save(dataframe, csv_path)

    print(
        f"  Saved {len(dataframe):,} weather records"
    )

    return dataframe


# ============================================================
# MAIN DOWNLOAD PROCESS
# ============================================================

def main():

    print("=" * 65)
    print("BALTIC POWER PRICE COMPASS")
    print("THREE-YEAR HISTORICAL DATA COLLECTION")
    print("=" * 65)

    print(f"Electricity period: {START_DATE} to {END_DATE}")
    print(
        f"Weather period:     {START_DATE} to "
        f"{WEATHER_END_DATE}"
    )

    electricity_frames = []
    weather_frames = []

    periods = list(month_periods(START_DATE, END_DATE))

    print(f"\nTotal monthly chunks: {len(periods)}")

    # ---------------- ELECTRICITY ----------------

    print("\n========== ELERING ELECTRICITY ==========")

    for index, (month_name, month_start, month_end) in enumerate(
        periods,
        start=1
    ):
        print(f"\nElectricity chunk {index}/{len(periods)}")

        try:
            frame = download_electricity_month(
                month_name,
                month_start,
                month_end
            )

            electricity_frames.append(frame)

        except Exception as error:
            print(f"ERROR in electricity {month_name}: {error}")
            raise

        time.sleep(0.5)

    # ---------------- WEATHER ----------------

    print("\n========== OPEN-METEO ERA5 WEATHER ==========")

    weather_periods = list(
        month_periods(START_DATE, WEATHER_END_DATE)
    )

    for index, (month_name, month_start, month_end) in enumerate(
        weather_periods,
        start=1
    ):
        print(f"\nWeather chunk {index}/{len(weather_periods)}")

        try:
            frame = download_weather_month(
                month_name,
                month_start,
                month_end
            )

            weather_frames.append(frame)

        except Exception as error:
            print(f"ERROR in weather {month_name}: {error}")
            raise

        time.sleep(0.5)

    # ---------------- COMBINE ----------------

    print("\n========== COMBINING DATA ==========")

    electricity = pd.concat(
        electricity_frames,
        ignore_index=True
    )

    weather = pd.concat(
        weather_frames,
        ignore_index=True
    )

    electricity = electricity.drop_duplicates(
        subset=["zone", "timestamp"]
    )

    weather = weather.drop_duplicates(
        subset=["timestamp"]
    )

    electricity = electricity.sort_values(
        ["zone", "ts_utc"]
    ).reset_index(drop=True)

    weather = weather.sort_values(
        "ts_utc"
    ).reset_index(drop=True)

    electricity_path = (
        ROOT / "data" / "processed"
        / "electricity_all_zones.csv"
    )

    weather_path = (
        ROOT / "data" / "processed"
        / "weather_riga_hourly.csv"
    )

    atomic_csv_save(electricity, electricity_path)
    atomic_csv_save(weather, weather_path)

    # ---------------- SUMMARY ----------------

    print("\n========== FINAL COLLECTION SUMMARY ==========")

    print(f"Electricity records: {len(electricity):,}")
    print(f"Weather records:     {len(weather):,}")

    print("\nElectricity records by zone:")
    print(
        electricity.groupby("zone")
        .size()
        .to_string()
    )

    print("\nElectricity date coverage:")
    print(
        electricity.groupby("zone")["ts_utc"]
        .agg(["min", "max"])
        .to_string()
    )

    print("\nElectricity missing values:")
    print(electricity.isna().sum().to_string())

    print("\nWeather date coverage:")
    print(weather["ts_utc"].agg(["min", "max"]))

    print("\nWeather missing values:")
    print(weather[WEATHER_VARIABLES].isna().sum().to_string())

    print("\nSaved combined datasets:")
    print(electricity_path)
    print(weather_path)

    print("\nHISTORICAL DATA COLLECTION COMPLETED.")


if __name__ == "__main__":
    main()
