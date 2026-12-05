
"""
Script 27: Deep error analysis for Baltic Power Price Compass.

Analyses:
1. Overall test performance: Ridge vs both baselines.
2. Performance by electricity market.
3. Performance by delivery hour.
4. Performance by month.
5. High-price event performance.
6. Negative-price performance.
7. Largest individual prediction errors.
8. Prediction bias and residual distribution.

High-price thresholds:
Market-specific 99th percentile calculated using TRAINING
observations only, avoiding test-data leakage.

Input:
- data/processed/day_ahead_forecasting_dataset.csv
- reports/forecasting/test_predictions.csv

Outputs:
- reports/forecasting/error_analysis/
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = (
    ROOT / "data" / "processed"
    / "day_ahead_forecasting_dataset.csv"
)

PREDICTIONS_FILE = (
    ROOT / "reports" / "forecasting"
    / "test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "forecasting"
    / "error_analysis"
)

FIGURE_DIR = OUTPUT_DIR / "figures"

TARGET = "target_price_eur_mwh"

MODEL_COLUMN = "predicted_price_eur_mwh"

BASELINES = {
    "Persistence": "baseline_persistence",
    "168-hour Naive": "baseline_seasonal_naive",
}

MARKETS = ["EE", "LT", "LV"]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) == 0:
        return {
            "observations": 0,
            "MAE": None,
            "RMSE": None,
            "R2": None,
            "WAPE_percent": None,
            "Mean_Error": None,
        }

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    if len(actual) >= 2 and np.var(actual) > 0:
        r2 = 1 - (
            np.sum(errors ** 2)
            / np.sum((actual - np.mean(actual)) ** 2)
        )
    else:
        r2 = np.nan

    denominator = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(errors))
        / denominator * 100
        if denominator > 0
        else np.nan
    )

    return {
        "observations": int(len(actual)),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "WAPE_percent": float(wape),
        "Mean_Error": float(np.mean(errors)),
    }


def compare_models(data, group_name, group_value):

    rows = []

    actual = data[TARGET].to_numpy(dtype=float)

    model_columns = {
        "Ridge Regression": MODEL_COLUMN,
        **BASELINES,
    }

    for model_name, prediction_column in model_columns.items():

        predicted = data[
            prediction_column
        ].to_numpy(dtype=float)

        metrics = calculate_metrics(
            actual,
            predicted
        )

        rows.append({
            "group": group_name,
            "group_value": str(group_value),
            "model": model_name,
            **metrics,
        })

    return rows


def save_csv(data, filename):

    path = OUTPUT_DIR / filename

    data.to_csv(
        path,
        index=False
    )

    print("Saved:", path)


def save_figure(filename):

    path = FIGURE_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Figure saved:", path)


# ============================================================
# 3. LOAD INPUT DATA
# ============================================================

section("LOADING TEST PREDICTIONS AND ORIGINAL DATASET")

if not DATASET_FILE.exists():
    raise FileNotFoundError(DATASET_FILE)

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

dataset = pd.read_csv(
    DATASET_FILE,
    low_memory=False
)

predictions = pd.read_csv(
    PREDICTIONS_FILE,
    low_memory=False
)

required_prediction_columns = [
    "delivery_date",
    "target_timestamp_utc",
    "target_timestamp_local",
    "zone",
    TARGET,
    "baseline_persistence",
    "baseline_seasonal_naive",
    MODEL_COLUMN,
]

missing = [
    column
    for column in required_prediction_columns
    if column not in predictions.columns
]

if missing:
    raise ValueError(
        f"Missing prediction columns: {missing}"
    )

dataset["zone"] = (
    dataset["zone"].astype(str).str.upper()
)

predictions["zone"] = (
    predictions["zone"].astype(str).str.upper()
)

predictions["delivery_date"] = pd.to_datetime(
    predictions["delivery_date"],
    errors="raise"
)

dataset["delivery_date"] = pd.to_datetime(
    dataset["delivery_date"],
    errors="raise"
)

numeric_columns = [
    TARGET,
    "baseline_persistence",
    "baseline_seasonal_naive",
    MODEL_COLUMN,
]

for column in numeric_columns:

    predictions[column] = pd.to_numeric(
        predictions[column],
        errors="raise"
    )

if predictions[numeric_columns].isna().any().any():
    raise ValueError(
        "Missing values found in test predictions."
    )

if not np.isfinite(
    predictions[numeric_columns].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Infinite values found in test predictions."
    )

if predictions.duplicated(
    subset=["zone", "target_timestamp_utc"]
).any():
    raise ValueError(
        "Duplicate market/UTC timestamps in test predictions."
    )

predictions["hour"] = pd.to_datetime(
    predictions["target_timestamp_local"],
    utc=True
).dt.hour

# The local timestamp includes its UTC offset.
# Extract the local clock hour directly from the ISO timestamp.
predictions["hour"] = (
    predictions["target_timestamp_local"]
    .str.slice(11, 13)
    .astype(int)
)

predictions["month"] = (
    predictions["delivery_date"].dt.month
)

predictions["year"] = (
    predictions["delivery_date"].dt.year
)

predictions["prediction_error"] = (
    predictions[TARGET]
    - predictions[MODEL_COLUMN]
)

predictions["absolute_error"] = (
    predictions["prediction_error"].abs()
)

predictions["squared_error"] = (
    predictions["prediction_error"] ** 2
)

print("Original dataset shape:", dataset.shape)
print("Test predictions shape:", predictions.shape)
print("Markets:", sorted(predictions["zone"].unique()))
print("Test observations:", len(predictions))


# ============================================================
# 4. OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 5. OVERALL MODEL COMPARISON
# ============================================================

section("OVERALL TEST MODEL COMPARISON")

overall_rows = compare_models(
    predictions,
    "Overall",
    "All markets"
)

overall_results = pd.DataFrame(
    overall_rows
).sort_values(
    "MAE"
).reset_index(drop=True)

print(
    overall_results.to_string(index=False)
)

save_csv(
    overall_results,
    "overall_test_model_comparison.csv"
)


# ============================================================
# 6. MARKET-LEVEL PERFORMANCE
# ============================================================

section("MODEL PERFORMANCE BY MARKET")

market_rows = []

for market in MARKETS:

    market_data = predictions[
        predictions["zone"] == market
    ].copy()

    market_rows.extend(
        compare_models(
            market_data,
            "Market",
            market
        )
    )

market_results = pd.DataFrame(
    market_rows
)

print(
    market_results.to_string(index=False)
)

save_csv(
    market_results,
    "market_level_model_comparison.csv"
)


# ============================================================
# 7. DELIVERY-HOUR PERFORMANCE
# ============================================================

section("RIDGE PERFORMANCE BY DELIVERY HOUR")

hour_rows = []

for hour in sorted(
    predictions["hour"].unique()
):

    hour_data = predictions[
        predictions["hour"] == hour
    ]

    metrics = calculate_metrics(
        hour_data[TARGET],
        hour_data[MODEL_COLUMN]
    )

    hour_rows.append({
        "hour": int(hour),
        **metrics,
    })

hour_results = pd.DataFrame(
    hour_rows
).sort_values(
    "hour"
)

print(
    hour_results.to_string(index=False)
)

save_csv(
    hour_results,
    "hourly_error_analysis.csv"
)


# ============================================================
# 8. MONTHLY PERFORMANCE
# ============================================================

section("RIDGE PERFORMANCE BY MONTH")

month_rows = []

for month in sorted(
    predictions["month"].unique()
):

    month_data = predictions[
        predictions["month"] == month
    ]

    metrics = calculate_metrics(
        month_data[TARGET],
        month_data[MODEL_COLUMN]
    )

    month_rows.append({
        "month": int(month),
        **metrics,
    })

month_results = pd.DataFrame(
    month_rows
).sort_values(
    "month"
)

print(
    month_results.to_string(index=False)
)

save_csv(
    month_results,
    "monthly_error_analysis.csv"
)


# ============================================================
# 9. HIGH-PRICE EVENT ANALYSIS
# ============================================================

section("HIGH-PRICE EVENT ANALYSIS")

# Calculate market-specific thresholds from TRAINING data only.
training_data = dataset[
    dataset["dataset_split"] == "train"
].copy()

high_price_thresholds = {}

for market in MARKETS:

    training_market = training_data[
        training_data["zone"] == market
    ]

    threshold = float(
        training_market[TARGET].quantile(0.99)
    )

    high_price_thresholds[market] = threshold

    print(
        market,
        "training 99th percentile threshold:",
        round(threshold, 3),
        "EUR/MWh"
    )

predictions["high_price_threshold"] = (
    predictions["zone"].map(
        high_price_thresholds
    )
)

predictions["price_category"] = np.where(
    predictions[TARGET]
    >= predictions["high_price_threshold"],
    "High-price event",
    "Other prices"
)

extreme_rows = []

for category in [
    "High-price event",
    "Other prices",
]:

    category_data = predictions[
        predictions["price_category"] == category
    ]

    metrics = calculate_metrics(
        category_data[TARGET],
        category_data[MODEL_COLUMN]
    )

    extreme_rows.append({
        "category": category,
        **metrics,
        "actual_mean": float(
            category_data[TARGET].mean()
        ),
        "actual_min": float(
            category_data[TARGET].min()
        ),
        "actual_max": float(
            category_data[TARGET].max()
        ),
    })

extreme_results = pd.DataFrame(
    extreme_rows
)

print(
    extreme_results.to_string(index=False)
)

save_csv(
    extreme_results,
    "high_price_event_analysis.csv"
)


# High-price model comparison.
high_price_rows = []

for market in MARKETS:

    market_data = predictions[
        predictions["zone"] == market
    ]

    event_data = market_data[
        market_data["price_category"] == "High-price event"
    ]

    high_price_rows.extend(
        compare_models(
            event_data,
            "High-price event market",
            market
        )
    )

high_price_market_results = pd.DataFrame(
    high_price_rows
)

print("\nHigh-price event comparison by market:")

print(
    high_price_market_results.to_string(index=False)
)

save_csv(
    high_price_market_results,
    "high_price_event_by_market.csv"
)


# ============================================================
# 10. NEGATIVE-PRICE ANALYSIS
# ============================================================

section("NEGATIVE-PRICE ANALYSIS")

negative_data = predictions[
    predictions[TARGET] < 0
].copy()

nonnegative_data = predictions[
    predictions[TARGET] >= 0
].copy()

negative_rows = []

for category, subset in [
    ("Negative prices", negative_data),
    ("Zero or positive prices", nonnegative_data),
]:

    metrics = calculate_metrics(
        subset[TARGET],
        subset[MODEL_COLUMN]
    )

    negative_rows.append({
        "category": category,
        **metrics,
    })

negative_results = pd.DataFrame(
    negative_rows
)

print(
    negative_results.to_string(index=False)
)

save_csv(
    negative_results,
    "negative_price_analysis.csv"
)


# ============================================================
# 11. PREDICTION BIAS
# ============================================================

section("PREDICTION BIAS ANALYSIS")

# Error = actual - predicted.
# Positive mean error indicates underprediction.
# Negative mean error indicates overprediction.

bias_rows = []

for market in MARKETS:

    subset = predictions[
        predictions["zone"] == market
    ]

    errors = subset["prediction_error"]

    bias_rows.append({

        "zone": market,

        "observations": int(len(subset)),

        "mean_error_actual_minus_predicted": float(
            errors.mean()
        ),

        "median_error": float(
            errors.median()
        ),

        "underprediction_count": int(
            (errors > 0).sum()
        ),

        "overprediction_count": int(
            (errors < 0).sum()
        ),

        "exact_prediction_count": int(
            (errors == 0).sum()
        ),

        "underprediction_percentage": float(
            (errors > 0).mean() * 100
        ),

    })

bias_results = pd.DataFrame(
    bias_rows
)

print(
    bias_results.to_string(index=False)
)

save_csv(
    bias_results,
    "prediction_bias_by_market.csv"
)


# ============================================================
# 12. LARGEST INDIVIDUAL PREDICTION ERRORS
# ============================================================

section("LARGEST INDIVIDUAL PREDICTION ERRORS")

largest_errors = predictions.sort_values(
    "absolute_error",
    ascending=False
).head(30).copy()

largest_columns = [
    "delivery_date",
    "target_timestamp_local",
    "zone",
    TARGET,
    MODEL_COLUMN,
    "prediction_error",
    "absolute_error",
    "baseline_persistence",
    "baseline_seasonal_naive",
    "price_category",
]

largest_errors = largest_errors[
    largest_columns
]

print(
    largest_errors.head(15).to_string(index=False)
)

save_csv(
    largest_errors,
    "largest_30_prediction_errors.csv"
)


# ============================================================
# 13. ERROR ANALYSIS FIGURES
# ============================================================

section("GENERATING ERROR ANALYSIS FIGURES")

# Figure 1: MAE by market and model.
market_plot = market_results.pivot(
    index="group_value",
    columns="model",
    values="MAE"
)

market_plot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title(
    "Test MAE by Baltic Electricity Market"
)

plt.xlabel("Market")
plt.ylabel("MAE (EUR/MWh)")

plt.xticks(rotation=0)

plt.legend(
    title="Model"
)

save_figure(
    "16_test_mae_by_market.png"
)


# Figure 2: Hourly MAE.
plt.figure(figsize=(11, 6))

plt.plot(
    hour_results["hour"],
    hour_results["MAE"],
    marker="o"
)

plt.title(
    "Ridge Regression Test MAE by Delivery Hour"
)

plt.xlabel("Local delivery hour")
plt.ylabel("MAE (EUR/MWh)")

plt.xticks(range(24))

plt.grid(
    alpha=0.25
)

save_figure(
    "17_hourly_mae.png"
)


# Figure 3: Monthly MAE.
plt.figure(figsize=(10, 6))

plt.plot(
    month_results["month"],
    month_results["MAE"],
    marker="o"
)

plt.title(
    "Ridge Regression Test MAE by Month"
)

plt.xlabel("Month")
plt.ylabel("MAE (EUR/MWh)")

plt.xticks(range(1, 13))

plt.grid(
    alpha=0.25
)

save_figure(
    "18_monthly_mae.png"
)


# Figure 4: Residual distribution.
plt.figure(figsize=(10, 6))

plt.hist(
    predictions["prediction_error"],
    bins=70
)

plt.axvline(
    0,
    linestyle="--"
)

plt.title(
    "Ridge Regression Test Residual Distribution"
)

plt.xlabel("Actual - Predicted (EUR/MWh)")
plt.ylabel("Frequency")

save_figure(
    "19_residual_distribution.png"
)


# Figure 5: Actual vs predicted price.
plt.figure(figsize=(8, 8))

plt.scatter(
    predictions[TARGET],
    predictions[MODEL_COLUMN],
    alpha=0.2
)

minimum = min(
    predictions[TARGET].min(),
    predictions[MODEL_COLUMN].min()
)

maximum = max(
    predictions[TARGET].max(),
    predictions[MODEL_COLUMN].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title(
    "Actual vs Predicted Electricity Prices"
)

plt.xlabel("Actual price (EUR/MWh)")
plt.ylabel("Predicted price (EUR/MWh)")

save_figure(
    "20_actual_vs_predicted.png"
)


# Figure 6: High-price event comparison.
plt.figure(figsize=(8, 6))

plt.bar(
    extreme_results["category"],
    extreme_results["MAE"]
)

plt.title(
    "Ridge MAE: High-Price Events vs Other Prices"
)

plt.xlabel("Price category")
plt.ylabel("MAE (EUR/MWh)")

plt.xticks(
    rotation=10
)

save_figure(
    "21_high_price_event_mae.png"
)


# ============================================================
# 14. SAVE SUMMARY
# ============================================================

section("SAVING ERROR ANALYSIS SUMMARY")

summary = {

    "project": "Baltic Power Price Compass",

    "analysis": "Deep test-set error analysis",

    "test_observations": int(
        len(predictions)
    ),

    "markets": MARKETS,

    "overall_model_comparison": (
        overall_results.to_dict(
            orient="records"
        )
    ),

    "market_level_comparison": (
        market_results.to_dict(
            orient="records"
        )
    ),

    "hourly_metrics": (
        hour_results.to_dict(
            orient="records"
        )
    ),

    "monthly_metrics": (
        month_results.to_dict(
            orient="records"
        )
    ),

    "high_price_thresholds_from_training_data": (
        high_price_thresholds
    ),

    "high_price_event_analysis": (
        extreme_results.to_dict(
            orient="records"
        )
    ),

    "high_price_event_by_market": (
        high_price_market_results.to_dict(
            orient="records"
        )
    ),

    "negative_price_analysis": (
        negative_results.to_dict(
            orient="records"
        )
    ),

    "prediction_bias": (
        bias_results.to_dict(
            orient="records"
        )
    ),

    "largest_error_rows": (
        largest_errors.to_dict(
            orient="records"
        )
    ),

    "error_definition": (
        "Actual price minus predicted price. "
        "Positive means underprediction; negative means overprediction."
    ),

    "high_price_definition": (
        "Actual test price at or above the market-specific "
        "99th percentile calculated using training observations only."
    ),

    "methodological_notes": [

        "The original trained model was not modified.",

        "The original test predictions were not regenerated.",

        "High-price thresholds use training data only.",

        "Negative electricity prices are analysed separately.",

        "MAPE is not used.",

        "Test results remain the original final evaluation.",

    ],

}


summary_file = (
    OUTPUT_DIR / "error_analysis_summary.json"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False,
        default=str
    )

print("Summary saved:", summary_file)



# ============================================================
# 15. FINAL REPORT
# ============================================================

section("SCRIPT 27 COMPLETED SUCCESSFULLY")

print("Test observations:", len(predictions))

print("\nOverall test MAE:")

print(
    overall_results[
        ["model", "MAE", "RMSE", "R2", "WAPE_percent"]
    ].to_string(index=False)
)

print("\nMarket-level analysis saved.")

print("Hourly analysis saved.")

print("Monthly analysis saved.")

print("High-price event analysis saved.")

print("Negative-price analysis saved.")

print("Prediction bias analysis saved.")

print("Largest prediction errors saved.")

print("\nOutput directory:", OUTPUT_DIR)

print("\nAll error analysis completed.")
