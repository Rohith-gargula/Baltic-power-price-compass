
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "electricity_all_zones.csv"

df = pd.read_csv(FILE)
df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)

print("=" * 65)
print("INTERVAL TRANSITION AND DATA GAP INSPECTION")
print("=" * 65)

# --------------------------------------------------
# 1. DAILY COUNTS IN SEPTEMBER/OCTOBER 2025
# --------------------------------------------------

print("\n========== SEPTEMBER/OCTOBER 2025 DAILY COUNTS ==========")

transition = df[
    df["ts_utc"].between(
        "2025-09-28",
        "2025-10-03",
        inclusive="left"
    )
].copy()

transition["date"] = transition["ts_utc"].dt.strftime("%Y-%m-%d")

for zone in ["LV", "LT", "EE"]:
    print(f"\n{zone}:")
    print(
        transition[transition["zone"] == zone]
        .groupby("date")
        .size()
        .to_string()
    )

# --------------------------------------------------
# 2. SHOW ALL RECORDS AROUND TRANSITION
# --------------------------------------------------

print("\n========== TRANSITION TIMESTAMPS ==========")

for zone in ["LV", "LT", "EE"]:
    print(f"\n{zone}:")

    data = transition[
        transition["zone"] == zone
    ].sort_values("ts_utc")

    print(data[
        ["ts_utc", "price_eur_mwh"]
    ].to_string(index=False))

# --------------------------------------------------
# 3. INSPECT DECEMBER 2026
# --------------------------------------------------

print("\n========== DECEMBER 2026 DAILY COUNTS ==========")

december = df[
    df["ts_utc"].between(
        "2026-12-01",
        "2026-12-06",
        inclusive="left"
    )
].copy()

december["date"] = december["ts_utc"].dt.strftime("%Y-%m-%d")

for zone in ["LV", "LT", "EE"]:
    print(f"\n{zone}:")
    print(
        december[december["zone"] == zone]
        .groupby("date")
        .size()
        .to_string()
    )

# --------------------------------------------------
# 4. LAST 30 RECORDS PER ZONE
# --------------------------------------------------

print("\n========== LAST 30 RECORDS ==========")

for zone in ["LV", "LT", "EE"]:
    print(f"\n{zone}:")

    print(
        df[df["zone"] == zone]
        .sort_values("ts_utc")
        [["ts_utc", "price_eur_mwh"]]
        .tail(30)
        .to_string(index=False)
    )

# --------------------------------------------------
# 5. FIND NON-STANDARD INTERVAL GAPS
# --------------------------------------------------

print("\n========== NON-STANDARD TIMESTAMP GAPS ==========")

for zone in ["LV", "LT", "EE"]:
    data = (
        df[df["zone"] == zone]
        .sort_values("ts_utc")
        .copy()
    )

    data["gap"] = data["ts_utc"].diff()

    unusual = data[
        data["gap"].notna()
        & ~data["gap"].isin([
            pd.Timedelta(hours=1),
            pd.Timedelta(minutes=15)
        ])
    ]

    print(f"\n{zone}: {len(unusual)} unusual gaps")

    if not unusual.empty:
        print(
            unusual[
                ["ts_utc", "gap"]
            ].head(30).to_string(index=False)
        )

print("\nINSPECTION COMPLETED.")
