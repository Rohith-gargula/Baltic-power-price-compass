
from pathlib import Path
import nbformat as nbf

# ============================================================
# BALTIC POWER PRICE COMPASS
# Professional Exploratory Data Analysis Notebook Generator
# Author: Rohith Goud Gargula
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = NOTEBOOK_DIR / "01_eda_price_compass.ipynb"

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ------------------------------------------------------------
# 1. INTRODUCTION
# ------------------------------------------------------------

md("""
# Baltic Power Price Compass
### Three-Year Electricity Market Analysis of Latvia, Lithuania and Estonia

**Author:** Rohith Goud Gargula
**Project:** Baltic Power Price Compass
**Study period:** 5 December 2023 to 5 December 2026
**Primary market:** Latvia
**Comparison markets:** Lithuania and Estonia

---

## Research objectives

This notebook investigates electricity wholesale price behaviour across the Baltic electricity markets.

The analysis aims to:

1. Understand long-term electricity price movements.
2. Compare price levels across Latvia, Lithuania and Estonia.
3. Identify daily, weekly and seasonal patterns.
4. Measure price volatility and extreme price events.
5. Investigate relationships between the three electricity markets.
6. Explore associations between Riga weather conditions and Latvian electricity prices.
7. Evaluate data quality and identify analytical limitations.

**Important:** Wholesale electricity prices are not household retail electricity bills. They exclude items such as network charges, taxes and supplier margins.

### Data sources

- Electricity prices: Elering electricity market API.
- Weather observations: Open-Meteo Historical Weather API, ERA5 reanalysis.
- Weather location: Riga, Latvia.

All timestamps are stored in UTC for consistent cross-market comparisons. Local-time analysis uses the Europe/Riga timezone.
""")

# ------------------------------------------------------------
# 2. IMPORTS AND CONFIGURATION
# ------------------------------------------------------------

md("""
## 1. Environment and analytical configuration

Import the libraries, configure the visual style and load the merged dataset.
""")

code("""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if not (ROOT / "data" / "processed").exists():
    ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else ROOT

DATA_PATH = ROOT / "data" / "processed" / "energy_weather_hourly.csv"
FIGURE_DIR = ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "LV": "#176B87",
    "LT": "#13B8A6",
    "EE": "#F5B942",
    "navy": "#10243A",
    "coral": "#F07852",
    "violet": "#9B7EDE",
    "grey": "#64748B"
}

COUNTRY_NAMES = {
    "LV": "Latvia",
    "LT": "Lithuania",
    "EE": "Estonia"
}

plt.rcParams.update({
    "figure.figsize": (13, 6),
    "figure.dpi": 120,
    "savefig.dpi": 180,
    "axes.facecolor": "#F7F9FC",
    "figure.facecolor": "white",
    "axes.edgecolor": "#DCE3EA",
    "axes.labelcolor": PALETTE["navy"],
    "text.color": PALETTE["navy"],
    "xtick.color": PALETTE["navy"],
    "ytick.color": PALETTE["navy"],
    "axes.titleweight": "bold",
    "axes.titlepad": 16,
    "font.size": 10,
    "grid.color": "#DCE3EA",
    "grid.alpha": 0.65
})

sns.set_theme(style="whitegrid", font_scale=1.0)

df = pd.read_csv(DATA_PATH)

df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
df["price_eur_mwh"] = pd.to_numeric(df["price_eur_mwh"], errors="coerce")

df = df.sort_values(["zone", "ts_utc"]).reset_index(drop=True)

required = {"ts_utc", "zone", "price_eur_mwh"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Required columns missing: {missing}")

print("DATASET LOADED SUCCESSFULLY")
print("=" * 55)
print("Rows:", f"{len(df):,}")
print("Columns:", len(df.columns))
print("Countries:", sorted(df["zone"].dropna().unique()))
print("Start:", df["ts_utc"].min())
print("End:", df["ts_utc"].max())
print("Missing prices:", df["price_eur_mwh"].isna().sum())
""")

# ------------------------------------------------------------
# 3. DATA QUALITY
# ------------------------------------------------------------

md("""
## 2. Data quality and coverage audit

Before interpreting the market, assess the integrity of the dataset.

The electricity data includes both original hourly observations and hourly averages derived from 15-minute observations. The source-resolution column makes this distinction visible.
""")

code("""
quality = pd.DataFrame({
    "Metric": [
        "Total observations",
        "Unique timestamps",
        "Duplicate country-timestamp records",
        "Missing electricity prices",
        "Countries represented",
        "Start timestamp",
        "End timestamp"
    ],
    "Result": [
        f"{len(df):,}",
        f"{df['ts_utc'].nunique():,}",
        f"{df.duplicated(['zone', 'ts_utc']).sum():,}",
        f"{df['price_eur_mwh'].isna().sum():,}",
        ", ".join(sorted(df['zone'].dropna().unique())),
        str(df['ts_utc'].min()),
        str(df['ts_utc'].max())
    ]
})

display(quality)

print("\\nObservations per country")
display(df.groupby("zone").agg(
    observations=("price_eur_mwh", "count"),
    first_observation=("ts_utc", "min"),
    last_observation=("ts_utc", "max")
))

print("\\nSource resolution")
if "source_resolution" in df.columns:
    display(pd.crosstab(df["zone"], df["source_resolution"]))

print("\\nWeather completeness")
if "weather_status" in df.columns:
    display(pd.crosstab(df["zone"], df["weather_status"]))

# Missingness visualisation
weather_cols = [
    c for c in [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "shortwave_radiation",
        "cloud_cover"
    ] if c in df.columns
]

if weather_cols:
    missing_pct = df[weather_cols].isna().mean().mul(100).sort_values()

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.barh(
        missing_pct.index,
        missing_pct.values,
        color=PALETTE["coral"]
    )
    ax.set_title("Weather Variable Missingness")
    ax.set_xlabel("Missing observations (%)")
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.grid(axis="x")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "01_weather_missingness.png", bbox_inches="tight")
    plt.show()
""")

# ------------------------------------------------------------
# 4. MARKET OVERVIEW
# ------------------------------------------------------------

md("""
## 3. Baltic electricity market overview

Compare the central tendency, dispersion and observed price range of each market.

Negative wholesale prices are retained because they are economically meaningful market observations. They are not treated as data errors merely because they are below zero.
""")

code("""
market_stats = df.groupby("zone")["price_eur_mwh"].agg(
    observations="count",
    mean="mean",
    median="median",
    std="std",
    minimum="min",
    maximum="max"
)

market_stats["range"] = market_stats["maximum"] - market_stats["minimum"]
market_stats["coefficient_of_variation"] = (
    market_stats["std"] / market_stats["mean"].abs()
)

market_stats.index = market_stats.index.map(COUNTRY_NAMES)
display(market_stats.round(2))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

zones = ["LV", "LT", "EE"]
means = df.groupby("zone")["price_eur_mwh"].mean().reindex(zones)
medians = df.groupby("zone")["price_eur_mwh"].median().reindex(zones)

axes[0].bar(
    [COUNTRY_NAMES[z] for z in zones],
    means.values,
    color=[PALETTE[z] for z in zones]
)
axes[0].set_title("Average Wholesale Electricity Price")
axes[0].set_ylabel("EUR/MWh")

axes[1].bar(
    [COUNTRY_NAMES[z] for z in zones],
    medians.values,
    color=[PALETTE[z] for z in zones]
)
axes[1].set_title("Median Wholesale Electricity Price")
axes[1].set_ylabel("EUR/MWh")

for ax in axes:
    ax.grid(axis="y")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "02_market_price_overview.png", bbox_inches="tight")
plt.show()
""")

# ------------------------------------------------------------
# 5. PRICE DISTRIBUTIONS
# ------------------------------------------------------------

md("""
## 4. Price distributions and market differences

Mean prices can be strongly affected by extreme events. Median values and distribution plots provide additional context.

The boxplot uses the full observations. Extreme values are not removed from the underlying dataset.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

sns.boxplot(
    data=df,
    x="zone",
    y="price_eur_mwh",
    hue="zone",
    palette=PALETTE,
    legend=False,
    showfliers=False,
    ax=axes[0]
)
axes[0].set_xticks(range(3))
axes[0].set_xticklabels(["Latvia", "Lithuania", "Estonia"])
axes[0].set_title("Price Distribution (Central Range)")
axes[0].set_xlabel("")
axes[0].set_ylabel("EUR/MWh")

for zone in zones:
    subset = df.loc[df["zone"] == zone, "price_eur_mwh"].dropna()
    sns.kdeplot(
        subset,
        label=COUNTRY_NAMES[zone],
        color=PALETTE[zone],
        linewidth=2,
        ax=axes[1]
    )

axes[1].set_title("Electricity Price Density")
axes[1].set_xlabel("EUR/MWh")
axes[1].legend()

plt.tight_layout()
plt.savefig(FIGURE_DIR / "03_price_distributions.png", bbox_inches="tight")
plt.show()

print("Negative-price observations")
display(
    df.assign(negative_price=df["price_eur_mwh"] < 0)
      .groupby("zone")["negative_price"]
      .agg(["sum", "mean"])
      .rename(columns={"sum": "negative_observations", "mean": "share"})
)
""")

# ------------------------------------------------------------
# 6. LONG TERM TRENDS
# ------------------------------------------------------------

md("""
## 5. Long-term electricity price trends

Daily average prices reduce short-term noise and help reveal broader market movements.

Only complete UTC calendar days are retained in this daily trend analysis. This avoids treating the final partial collection day as a complete day.
""")

code("""
daily = (
    df.groupby(["zone", pd.Grouper(key="ts_utc", freq="D")])
      .agg(
          daily_mean=("price_eur_mwh", "mean"),
          hourly_count=("price_eur_mwh", "count")
      )
      .reset_index()
)

daily = daily[daily["hourly_count"] == 24].copy()

fig, ax = plt.subplots(figsize=(15, 6))

for zone in zones:
    part = daily[daily["zone"] == zone]
    ax.plot(
        part["ts_utc"],
        part["daily_mean"],
        color=PALETTE[zone],
        label=COUNTRY_NAMES[zone],
        linewidth=1.2,
        alpha=0.85
    )

ax.set_title("Baltic Electricity Prices Ã¢â‚¬â€ Daily Average")
ax.set_ylabel("EUR/MWh")
ax.set_xlabel("Date (UTC)")
ax.legend()
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.xticks(rotation=35)
ax.grid(True)

plt.tight_layout()
plt.savefig(FIGURE_DIR / "04_daily_price_trends.png", bbox_inches="tight")
plt.show()
""")

# ------------------------------------------------------------
# 7. SEASONALITY
# ------------------------------------------------------------

md("""
## 6. Seasonal and calendar behaviour

Investigate differences by month, weekday and hour.

UTC is used for cross-market consistency. Local-time patterns are separately examined using the Europe/Riga timezone. Daylight-saving transitions can produce 23-hour or 25-hour local days.
""")

code("""
seasonal = df.copy()

seasonal["local_time"] = seasonal["ts_utc"].dt.tz_convert("Europe/Riga")
seasonal["local_hour"] = seasonal["local_time"].dt.hour
seasonal["weekday"] = seasonal["local_time"].dt.day_name()
seasonal["month"] = seasonal["local_time"].dt.month

weekday_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

hour_profile = seasonal.groupby(
    ["zone", "local_hour"]
)["price_eur_mwh"].mean().reset_index()

for zone in zones:
    part = hour_profile[hour_profile["zone"] == zone]
    axes[0].plot(
        part["local_hour"],
        part["price_eur_mwh"],
        marker="o",
        markersize=3,
        color=PALETTE[zone],
        label=COUNTRY_NAMES[zone]
    )

axes[0].set_title("Average Price by Riga Local Hour")
axes[0].set_xlabel("Hour of day")
axes[0].set_ylabel("EUR/MWh")
axes[0].set_xticks(range(0, 24, 2))
axes[0].legend()

weekday_profile = seasonal.groupby(
    ["zone", "weekday"]
)["price_eur_mwh"].mean().reset_index()

for zone in zones:
    part = weekday_profile[weekday_profile["zone"] == zone].copy()
    part["weekday"] = pd.Categorical(
        part["weekday"],
        categories=weekday_order,
        ordered=True
    )
    part = part.sort_values("weekday")

    axes[1].plot(
        part["weekday"].astype(str),
        part["price_eur_mwh"],
        marker="o",
        color=PALETTE[zone],
        label=COUNTRY_NAMES[zone]
    )

axes[1].set_title("Average Price by Weekday")
axes[1].tick_params(axis="x", rotation=35)
axes[1].set_ylabel("EUR/MWh")
axes[1].legend()

plt.tight_layout()
plt.savefig(FIGURE_DIR / "05_hourly_weekly_patterns.png", bbox_inches="tight")
plt.show()

monthly = seasonal.groupby(
    ["zone", "month"]
)["price_eur_mwh"].mean().reset_index()

plt.figure(figsize=(13, 6))
sns.lineplot(
    data=monthly,
    x="month",
    y="price_eur_mwh",
    hue="zone",
    palette=PALETTE,
    marker="o"
)
plt.xticks(range(1, 13))
plt.title("Average Electricity Price by Month")
plt.xlabel("Month (Riga local time)")
plt.ylabel("EUR/MWh")
plt.legend(title="Market", labels=["Latvia", "Lithuania", "Estonia"])
plt.tight_layout()
plt.savefig(FIGURE_DIR / "06_monthly_seasonality.png", bbox_inches="tight")
plt.show()
""")

# ------------------------------------------------------------
# 8. VOLATILITY AND EXTREME EVENTS
# ------------------------------------------------------------

md("""
## 7. Price volatility and extreme events

Electricity markets can experience sharp price increases and negative prices.

Extreme-price observations are identified using the 99th percentile separately for each country. This is a transparent statistical threshold rather than an arbitrary fixed EUR/MWh value.
""")

code("""
thresholds = df.groupby("zone")["price_eur_mwh"].quantile(0.99)

df["extreme_high_price"] = (
    df["price_eur_mwh"] >= df["zone"].map(thresholds)
)

print("99th percentile thresholds (EUR/MWh)")
display(thresholds.rename(index=COUNTRY_NAMES).to_frame("threshold"))

extreme_summary = df.groupby("zone").agg(
    observations=("price_eur_mwh", "count"),
    extreme_events=("extreme_high_price", "sum"),
    average_price=("price_eur_mwh", "mean"),
    standard_deviation=("price_eur_mwh", "std")
)

extreme_summary.index = extreme_summary.index.map(COUNTRY_NAMES)
display(extreme_summary.round(2))

rolling = df.sort_values(["zone", "ts_utc"]).copy()
rolling["rolling_24h_volatility"] = (
    rolling.groupby("zone")["price_eur_mwh"]
           .transform(lambda x: x.rolling(24, min_periods=18).std())
)

fig, ax = plt.subplots(figsize=(15, 6))

for zone in zones:
    part = rolling[rolling["zone"] == zone]
    ax.plot(
        part["ts_utc"],
        part["rolling_24h_volatility"],
        color=PALETTE[zone],
        label=COUNTRY_NAMES[zone],
        linewidth=1
    )

ax.set_title("Rolling 24-Observation Price Volatility")
ax.set_ylabel("Standard deviation (EUR/MWh)")
ax.set_xlabel("Timestamp (UTC)")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "07_rolling_volatility.png", bbox_inches="tight")
plt.show()

negative_summary = df.assign(
    negative=df["price_eur_mwh"] < 0
).groupby("zone").agg(
    negative_hours=("negative", "sum"),
    negative_share=("negative", "mean")
)

negative_summary.index = negative_summary.index.map(COUNTRY_NAMES)
display(negative_summary.round(4))
""")

# ------------------------------------------------------------
# 9. CROSS-MARKET RELATIONSHIPS
# ------------------------------------------------------------

md("""
## 8. Relationships between Baltic electricity markets

The three markets may move together because of interconnected electricity systems and shared regional market conditions.

Correlations are calculated using exact timestamp matches. Correlation indicates association, not causation.
""")

code("""
price_wide = df.pivot(
    index="ts_utc",
    columns="zone",
    values="price_eur_mwh"
)

correlation = price_wide.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="YlGnBu",
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=1,
    fmt=".3f"
)
plt.title("Baltic Electricity Price Correlation")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "08_market_correlation.png", bbox_inches="tight")
plt.show()

spread_data = price_wide.copy()
spread_data["LV_LT_spread"] = spread_data["LV"] - spread_data["LT"]
spread_data["LV_EE_spread"] = spread_data["LV"] - spread_data["EE"]
spread_data["LT_EE_spread"] = spread_data["LT"] - spread_data["EE"]

display(spread_data[
    ["LV_LT_spread", "LV_EE_spread", "LT_EE_spread"]
].describe().round(2))

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(
    spread_data.index,
    spread_data["LV_LT_spread"],
    color=PALETTE["violet"],
    linewidth=0.8
)
ax.axhline(0, color=PALETTE["navy"], linestyle="--")
ax.set_title("LatviaÃ¢â‚¬â€œLithuania Hourly Price Spread")
ax.set_ylabel("LV price minus LT price (EUR/MWh)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "09_lv_lt_price_spread.png", bbox_inches="tight")
plt.show()
""")

# ------------------------------------------------------------
# 10. WEATHER ANALYSIS
# ------------------------------------------------------------

md("""
## 9. Riga weather and Latvian electricity prices

Explore statistical associations between Riga weather observations and Latvian wholesale electricity prices.

**Important methodological limitation:** Riga weather observations are repeated across the three country rows in the merged dataset. Therefore, this analysis uses Latvia prices only. It does not treat the repeated weather records as independent observations for all three countries.

ERA5 is historical reanalysis data, not a day-ahead weather forecast. These observations are useful for historical exploratory analysis but must not be used as if they were weather forecasts in an operational prediction model.
""")

code("""
lv = df[df["zone"] == "LV"].copy()

weather_variables = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "shortwave_radiation",
    "cloud_cover"
]

weather_variables = [
    c for c in weather_variables if c in lv.columns
]

weather_data = lv[
    ["price_eur_mwh"] + weather_variables
].dropna()

print("Latvian observations with complete weather data:", f"{len(weather_data):,}")
print("Excluded due to missing weather:", f"{len(lv) - len(weather_data):,}")

weather_corr = weather_data.corr(numeric_only=True)

plt.figure(figsize=(10, 7))
sns.heatmap(
    weather_corr,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f",
    linewidths=0.5
)
plt.title("Latvian Electricity Price and Riga Weather Correlations")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "10_weather_correlation.png", bbox_inches="tight")
plt.show()

for variable in weather_variables:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.regplot(
        data=weather_data.sample(
            min(5000, len(weather_data)),
            random_state=42
        ),
        x=variable,
        y="price_eur_mwh",
        scatter_kws={"alpha": 0.18, "s": 12},
        line_kws={"color": PALETTE["coral"]},
        ax=ax
    )
    ax.set_title(f"Latvian Price vs {variable}")
    ax.set_ylabel("Electricity price (EUR/MWh)")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / f"weather_{variable}.png",
        bbox_inches="tight"
    )
    plt.show()
""")

# ------------------------------------------------------------
# 11. STATISTICAL TESTS
# ------------------------------------------------------------

md("""
## 10. Advanced statistical comparisons

A KruskalÃ¢â‚¬â€œWallis test compares the price distributions across the three countries.

This is a non-parametric test. Because hourly electricity observations are temporally dependent, the result should be interpreted as an exploratory distribution comparison, not as proof of independent observations or causality.
""")

code("""
groups = [
    df.loc[df["zone"] == zone, "price_eur_mwh"].dropna()
    for zone in zones
]

kruskal_result = stats.kruskal(*groups)

print("KruskalÃ¢â‚¬â€œWallis test")
print("-------------------")
print("H statistic:", round(kruskal_result.statistic, 4))
print("p-value:", f"{kruskal_result.pvalue:.6g}")

if kruskal_result.pvalue < 0.05:
    print("The observed price distributions differ statistically.")
else:
    print("No statistically significant distribution difference detected.")

print("\\nInterpretation caution:")
print(
    "Hourly prices are time-dependent and markets are interconnected. "
    "A conventional test does not account for temporal dependence."
)
""")

# ------------------------------------------------------------
# 12. FINDINGS
# ------------------------------------------------------------

md("""
## 11. Key analytical findings

Use the outputs above to develop evidence-based conclusions.

### Questions to answer in the final report

1. Which Baltic market has the highest average and median electricity price?
2. Which market displays the greatest price volatility?
3. How do hourly and weekday price patterns differ?
4. Are there seasonal price differences?
5. How frequently do negative prices occur?
6. How strongly are prices correlated across the three markets?
7. What do the LatviaÃ¢â‚¬â€œLithuania and LatviaÃ¢â‚¬â€œEstonia price spreads reveal?
8. Are any weather variables associated with Latvian electricity prices?
9. Which data limitations could affect future forecasting?

### Interpretation principles

- Correlation does not establish causation.
- Extreme price events can strongly influence averages.
- Historical weather reanalysis is not a forecast.
- Wholesale prices do not equal consumer retail bills.
- A strong historical relationship does not guarantee future predictive performance.
- Forecasting models must be evaluated on chronological holdout data.
""")

# ------------------------------------------------------------
# 13. EXPORT AND COMPLETION
# ------------------------------------------------------------

md("""
## 12. Exported analytical figures and reproducibility

All figures generated by this notebook are saved in `reports/figures/`.

The processed dataset is read from `data/processed/energy_weather_hourly.csv`. The raw source data is not modified.

**Project author:** Rohith Goud Gargula
**Project:** Baltic Power Price Compass
""")

code("""
print("EDA NOTEBOOK ANALYSIS COMPLETED")
print("=" * 55)
print("Dataset:", DATA_PATH)
print("Total observations:", f"{len(df):,}")
print("Figures directory:", FIGURE_DIR)
print("Number of saved figures:", len(list(FIGURE_DIR.glob("*.png"))))
print("Countries analysed:", ", ".join(COUNTRY_NAMES[z] for z in zones))
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.11.9"
    }
}

nbf.validate(nb)
nbf.write(nb, OUTPUT)

print("NOTEBOOK CREATED SUCCESSFULLY")
print("=" * 55)
print("File:", OUTPUT)
print("Total cells:", len(nb.cells))
print("Markdown cells:", sum(c.cell_type == "markdown" for c in nb.cells))
print("Code cells:", sum(c.cell_type == "code" for c in nb.cells))
print("Validation: PASSED")
