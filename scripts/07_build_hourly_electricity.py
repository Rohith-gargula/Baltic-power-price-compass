
from pathlib import Path
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "electricity_all_zones.csv"

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "electricity_hourly_all_zones.csv"
)

EXCEPTIONS_FILE = (
    ROOT / "data" / "processed" / "electricity_hourly_exceptions.csv"
)

AUDIT_FILE = (
    ROOT / "data" / "processed" / "electricity_hourly_audit.csv"
)

# ============================================================
# 2. LOAD AND VALIDATE SOURCE DATA
# ============================================================

print("\n========== STEP 7: HOURLY ELECTRICITY CONVERSION ==========")

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required_columns = {"ts_utc", "zone", "price_eur_mwh"}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)

df["zone"] = df["zone"].astype(str).str.upper().str.strip()

df["price_eur_mwh"] = pd.to_numeric(
    df["price_eur_mwh"],
    errors="coerce"
)

if df["price_eur_mwh"].isna().any():
    raise ValueError("Missing or invalid electricity prices found.")

if df.duplicated(["zone", "ts_utc"]).any():
    raise ValueError("Duplicate zone/timestamp records found.")

df = df.sort_values(["zone", "ts_utc"]).reset_index(drop=True)

print(f"Source records: {len(df):,}")
print(f"Countries: {sorted(df['zone'].unique())}")
print(f"Source date range: {df['ts_utc'].min()} to {df['ts_utc'].max()}")

# ============================================================
# 3. IDENTIFY HOURLY AND QUARTER-HOURLY PERIODS
# ============================================================

# A day/zone is considered to have quarter-hour data when
# timestamps at :15, :30, or :45 are present.
#
# The quarter-hour regime starts at the beginning of the hour
# containing the first non-zero-minute quarter-hour timestamp.
#
# Example: 30 September 2025
# 00:00 to 21:00 = original hourly records
# 22:00 to 23:45 = quarter-hour records

df["date_utc"] = df["ts_utc"].dt.date

quarter_rows = df[df["ts_utc"].dt.minute.isin([15, 30, 45])]

quarter_start = (
    quarter_rows
    .assign(
        quarter_start=lambda x: x["ts_utc"].dt.floor("h")
    )
    .groupby(["zone", "date_utc"])["quarter_start"]
    .min()
    .to_dict()
)

hourly_records = []
exception_records = []
audit_records = []

# ============================================================
# 4. PROCESS EACH COUNTRY AND UTC DATE
# ============================================================

for (zone, date), day in df.groupby(["zone", "date_utc"]):

    day = day.sort_values("ts_utc").copy()

    start = quarter_start.get((zone, date))

    # --------------------------------------------------------
    # CASE A: Entire day contains original hourly observations
    # --------------------------------------------------------

    if start is None:

        for _, row in day.iterrows():

            hourly_records.append({
                "ts_utc": row["ts_utc"],
                "zone": zone,
                "price_eur_mwh": row["price_eur_mwh"],
                "source_resolution": "hourly_original",
                "quarter_hour_count": 0,
                "is_complete_hour": True
            })

        continue

    # --------------------------------------------------------
    # CASE B: Mixed or quarter-hour resolution day
    # --------------------------------------------------------

    original_hourly = day[day["ts_utc"] < start]

    quarter_data = day[day["ts_utc"] >= start].copy()

    # Preserve original hourly observations before transition.

    for _, row in original_hourly.iterrows():

        hourly_records.append({
            "ts_utc": row["ts_utc"],
            "zone": zone,
            "price_eur_mwh": row["price_eur_mwh"],
            "source_resolution": "hourly_original",
            "quarter_hour_count": 0,
            "is_complete_hour": True
        })

    # Group quarter-hour observations into UTC hours.

    quarter_data["hour_utc"] = quarter_data["ts_utc"].dt.floor("h")

    for hour, group in quarter_data.groupby("hour_utc"):

        count = len(group)

        # Four distinct quarter-hour timestamps are required.
        expected_timestamps = {
            hour + pd.Timedelta(minutes=0),
            hour + pd.Timedelta(minutes=15),
            hour + pd.Timedelta(minutes=30),
            hour + pd.Timedelta(minutes=45)
        }

        actual_timestamps = set(group["ts_utc"])

        is_complete = (
            count == 4
            and actual_timestamps == expected_timestamps
        )

        if is_complete:

            average_price = group["price_eur_mwh"].mean()

            hourly_records.append({
                "ts_utc": hour,
                "zone": zone,
                "price_eur_mwh": average_price,
                "source_resolution": "quarter_hour_aggregated",
                "quarter_hour_count": 4,
                "is_complete_hour": True
            })

        else:

            exception_records.append({
                "hour_utc": hour,
                "zone": zone,
                "observed_quarter_hour_count": count,
                "expected_quarter_hour_count": 4,
                "observed_timestamps": "; ".join(
                    sorted(group["ts_utc"].astype(str).tolist())
                ),
                "is_complete_hour": False
            })

# ============================================================
# 5. CREATE FINAL HOURLY DATASET
# ============================================================

hourly = pd.DataFrame(hourly_records)

hourly["ts_utc"] = pd.to_datetime(hourly["ts_utc"], utc=True)

hourly = hourly.sort_values(
    ["zone", "ts_utc"]
).reset_index(drop=True)

if hourly.duplicated(["zone", "ts_utc"]).any():
    raise ValueError(
        "Duplicate timestamps appeared after hourly conversion."
    )

hourly = hourly[
    [
        "ts_utc",
        "zone",
        "price_eur_mwh",
        "source_resolution",
        "quarter_hour_count",
        "is_complete_hour"
    ]
]

# ============================================================
# 6. CREATE EXCEPTIONS REPORT
# ============================================================

exceptions = pd.DataFrame(exception_records)

if exceptions.empty:
    exceptions = pd.DataFrame(columns=[
        "hour_utc",
        "zone",
        "observed_quarter_hour_count",
        "expected_quarter_hour_count",
        "observed_timestamps",
        "is_complete_hour"
    ])

# ============================================================
# 7. CREATE AUDIT REPORT
# ============================================================

for zone in sorted(df["zone"].unique()):

    source_zone = df[df["zone"] == zone]
    output_zone = hourly[hourly["zone"] == zone]

    exception_zone = exceptions[exceptions["zone"] == zone]

    original_count = (
        output_zone["source_resolution"] == "hourly_original"
    ).sum()

    aggregated_count = (
        output_zone["source_resolution"] == "quarter_hour_aggregated"
    ).sum()

    audit_records.append({
        "zone": zone,
        "source_records": len(source_zone),
        "original_hourly_records_preserved": int(original_count),
        "complete_quarter_hour_groups_aggregated": int(aggregated_count),
        "incomplete_quarter_hour_groups": len(exception_zone),
        "final_hourly_records": len(output_zone),
        "first_timestamp_utc": output_zone["ts_utc"].min(),
        "last_timestamp_utc": output_zone["ts_utc"].max()
    })

audit = pd.DataFrame(audit_records)

# ============================================================
# 8. SAVE OUTPUT FILES
# ============================================================

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

hourly.to_csv(OUTPUT_FILE, index=False)
exceptions.to_csv(EXCEPTIONS_FILE, index=False)
audit.to_csv(AUDIT_FILE, index=False)

# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n========== CONVERSION COMPLETED ==========")

print(f"\nFinal hourly records: {len(hourly):,}")

print("\nRecords by country:")
print(
    hourly.groupby("zone").size().to_string()
)

print("\nSource resolution breakdown:")
print(
    hourly.groupby(
        ["zone", "source_resolution"]
    ).size().to_string()
)

print("\nConversion audit:")
print(audit.to_string(index=False))

print("\nIncomplete quarter-hour groups:")
print(len(exceptions))

if not exceptions.empty:
    print(exceptions.to_string(index=False))

print("\n========== OUTPUT FILES ==========")
print(OUTPUT_FILE)
print(EXCEPTIONS_FILE)
print(AUDIT_FILE)

print("\nSTEP 7 FINISHED.")
