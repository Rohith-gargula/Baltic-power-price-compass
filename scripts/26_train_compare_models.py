
"""
Script 26: Train and compare day-ahead electricity price forecasting models.

Models:
- Persistence baseline
- 168-hour naive baseline
- Ridge Regression
- Random Forest
- HistGradientBoosting

Evaluation:
- Chronological training and validation
- Select the best ML model using validation MAE
- Refit the selected model on train + validation
- Evaluate once on the untouched test set

Outputs:
- models/best_day_ahead_model.joblib
- reports/forecasting/validation_model_comparison.csv
- reports/forecasting/test_model_comparison.csv
- reports/forecasting/test_predictions.csv
- reports/forecasting/model_training_summary.json
- reports/forecasting/figures/
"""

from pathlib import Path
import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "day_ahead_forecasting_dataset.csv"
)

MODEL_DIR = ROOT / "models"

REPORT_DIR = ROOT / "reports" / "forecasting"

FIGURE_DIR = REPORT_DIR / "figures"

MODEL_FILE = (
    MODEL_DIR / "best_day_ahead_model.joblib"
)

VALIDATION_METRICS_FILE = (
    REPORT_DIR / "validation_model_comparison.csv"
)

TEST_METRICS_FILE = (
    REPORT_DIR / "test_model_comparison.csv"
)

PREDICTIONS_FILE = (
    REPORT_DIR / "test_predictions.csv"
)

SUMMARY_FILE = (
    REPORT_DIR / "model_training_summary.json"
)

RANDOM_STATE = 42

TARGET = "target_price_eur_mwh"

NUMERIC_FEATURES = [
    "last_known_price",
    "lag_24_hours_ago",
    "lag_168_hours_ago",
    "rolling_24_mean",
    "rolling_24_std",
    "rolling_24_min",
    "rolling_24_max",
    "rolling_168_mean",
    "rolling_168_std",
    "rolling_168_min",
    "rolling_168_max",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "utc_offset_minutes",
]

CATEGORICAL_FEATURES = [
    "zone",
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)

BASELINE_COLUMNS = {
    "Persistence": "baseline_persistence",
    "168-hour Naive": "baseline_seasonal_naive",
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    denominator = np.sum(
        np.abs(actual)
    )

    wape = (
        np.sum(np.abs(actual - predicted))
        / denominator * 100
        if denominator > 0
        else np.nan
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "WAPE_percent": float(wape),
    }


def evaluate_baselines(data, split_name):

    rows = []

    actual = data[TARGET].to_numpy()

    for name, column in BASELINE_COLUMNS.items():

        metrics = calculate_metrics(
            actual,
            data[column].to_numpy()
        )

        rows.append({
            "model": name,
            "model_type": "Baseline",
            "split": split_name,
            **metrics,
            "initial_training_seconds": 0.0,
        })

    return rows


def make_preprocessor():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        ),
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            ),
        ],
        remainder="drop"
    )


def create_models():

    return {

        "Ridge Regression": Ridge(
            alpha=10.0
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=5,
            max_features=0.8,
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=RANDOM_STATE
        ),

    }


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

section("LOADING FORECASTING DATASET")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)

required_columns = (
    FEATURES
    + [
        TARGET,
        "dataset_split",
        "delivery_date",
        "target_timestamp_utc",
        "target_timestamp_local",
        "baseline_persistence",
        "baseline_seasonal_naive",
    ]
)

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["delivery_date"] = pd.to_datetime(
    df["delivery_date"],
    errors="raise"
)

df["zone"] = (
    df["zone"]
    .astype(str)
    .str.upper()
)

df = df.sort_values(
    [
        "delivery_date",
        "zone",
        "target_timestamp_utc"
    ]
).reset_index(drop=True)

if df[FEATURES + [TARGET]].isna().any().any():
    raise ValueError(
        "Missing values found in model features or target."
    )

if not np.isfinite(
    df[FEATURES].select_dtypes(
        include=[np.number]
    ).to_numpy(dtype=float)
).all():
    raise ValueError(
        "Infinite numeric feature values detected."
    )

print("Dataset shape:", df.shape)
print("Markets:", sorted(df["zone"].unique()))
print("Feature count:", len(FEATURES))
print("Target:", TARGET)


# ============================================================
# 4. CREATE CHRONOLOGICAL SPLITS
# ============================================================

section("CREATING CHRONOLOGICAL SPLITS")

train = df[
    df["dataset_split"] == "train"
].copy()

validation = df[
    df["dataset_split"] == "validation"
].copy()

test = df[
    df["dataset_split"] == "test"
].copy()

if train.empty or validation.empty or test.empty:
    raise ValueError(
        "Training, validation or test split is empty."
    )

if not (
    train["delivery_date"].max()
    < validation["delivery_date"].min()
    <
    validation["delivery_date"].max()
    < test["delivery_date"].min()
):
    raise ValueError(
        "Chronological split ordering failed."
    )

print(
    "Training:",
    len(train),
    "|",
    train["delivery_date"].min().date(),
    "to",
    train["delivery_date"].max().date()
)

print(
    "Validation:",
    len(validation),
    "|",
    validation["delivery_date"].min().date(),
    "to",
    validation["delivery_date"].max().date()
)

print(
    "Test:",
    len(test),
    "|",
    test["delivery_date"].min().date(),
    "to",
    test["delivery_date"].max().date()
)

X_train = train[FEATURES]
y_train = train[TARGET]

X_validation = validation[FEATURES]
y_validation = validation[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]


# ============================================================
# 5. EVALUATE BASELINES ON VALIDATION
# ============================================================

section("VALIDATION BASELINE EVALUATION")

validation_rows = evaluate_baselines(
    validation,
    "validation"
)

for row in validation_rows:
    print(row)


# ============================================================
# 6. TRAIN AND COMPARE MACHINE LEARNING MODELS
# ============================================================

section("TRAINING MACHINE LEARNING MODELS")

models = create_models()

trained_models = {}

for model_name, estimator in models.items():

    print("\nTraining:", model_name)

    pipeline = Pipeline([
        (
            "preprocessor",
            make_preprocessor()
        ),
        (
            "model",
            estimator
        ),
    ])

    start_time = time.perf_counter()

    pipeline.fit(
        X_train,
        y_train
    )

    training_seconds = (
        time.perf_counter() - start_time
    )

    predictions = pipeline.predict(
        X_validation
    )

    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    row = {
        "model": model_name,
        "model_type": "Machine Learning",
        "split": "validation",
        **metrics,
        "initial_training_seconds": float(
            training_seconds
        ),
    }

    validation_rows.append(row)

    trained_models[model_name] = pipeline

    print("Training time:", round(training_seconds, 2), "seconds")
    print("Validation metrics:", metrics)


# ============================================================
# 7. SELECT BEST ML MODEL USING VALIDATION MAE
# ============================================================

section("SELECTING BEST MODEL")

ml_validation = [
    row
    for row in validation_rows
    if row["model_type"] == "Machine Learning"
]

if not ml_validation:
    raise ValueError(
        "No machine learning models were trained."
    )

best_row = min(
    ml_validation,
    key=lambda row: row["MAE"]
)

best_model_name = best_row["model"]

print("Selected model:", best_model_name)
print("Validation MAE:", round(best_row["MAE"], 4))
print("Validation RMSE:", round(best_row["RMSE"], 4))
print("Validation R2:", round(best_row["R2"], 4))


# Save validation results.
validation_results = pd.DataFrame(
    validation_rows
).sort_values(
    "MAE"
).reset_index(drop=True)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

validation_results.to_csv(
    VALIDATION_METRICS_FILE,
    index=False
)

print(
    "\nValidation comparison saved:",
    VALIDATION_METRICS_FILE
)


# ============================================================
# 8. REFIT SELECTED MODEL ON TRAIN + VALIDATION
# ============================================================

section("REFITTING SELECTED MODEL")

train_validation = pd.concat(
    [
        train,
        validation
    ],
    ignore_index=True
)

X_train_validation = (
    train_validation[FEATURES]
)

y_train_validation = (
    train_validation[TARGET]
)

final_estimator = create_models()[
    best_model_name
]

final_model = Pipeline([
    (
        "preprocessor",
        make_preprocessor()
    ),
    (
        "model",
        final_estimator
    ),
])

refit_start = time.perf_counter()

final_model.fit(
    X_train_validation,
    y_train_validation
)

refit_seconds = (
    time.perf_counter() - refit_start
)

print(
    "Final refit time:",
    round(refit_seconds, 2),
    "seconds"
)


# ============================================================
# 9. FINAL TEST EVALUATION
# ============================================================

section("FINAL UNTOUCHED TEST EVALUATION")

test_rows = evaluate_baselines(
    test,
    "test"
)

test_predictions = final_model.predict(
    X_test
)

selected_metrics = calculate_metrics(
    y_test,
    test_predictions
)

test_rows.append({

    "model": best_model_name,

    "model_type": "Selected Machine Learning",

    "split": "test",

    **selected_metrics,

    "initial_training_seconds": float(
        best_row["initial_training_seconds"]
    ),

})

test_results = pd.DataFrame(
    test_rows
).sort_values(
    "MAE"
).reset_index(drop=True)

test_results.to_csv(
    TEST_METRICS_FILE,
    index=False
)

print(test_results.to_string(index=False))


# ============================================================
# 10. PER-MARKET TEST EVALUATION
# ============================================================

section("TEST PERFORMANCE BY MARKET")

per_market_rows = []

for zone in sorted(test["zone"].unique()):

    zone_mask = (
        test["zone"].to_numpy() == zone
    )

    zone_actual = (
        y_test.to_numpy()[zone_mask]
    )

    zone_predictions = (
        test_predictions[zone_mask]
    )

    metrics = calculate_metrics(
        zone_actual,
        zone_predictions
    )

    per_market_rows.append({
        "zone": zone,
        "model": best_model_name,
        **metrics,
    })

    print(zone, metrics)

per_market_results = pd.DataFrame(
    per_market_rows
)

per_market_file = (
    REPORT_DIR / "test_per_market_metrics.csv"
)

per_market_results.to_csv(
    per_market_file,
    index=False
)


# ============================================================
# 11. SAVE TEST PREDICTIONS
# ============================================================

section("SAVING TEST PREDICTIONS")

predictions_df = test[
    [
        "delivery_date",
        "target_timestamp_utc",
        "target_timestamp_local",
        "zone",
        TARGET,
        "baseline_persistence",
        "baseline_seasonal_naive",
    ]
].copy()

predictions_df["selected_model"] = (
    best_model_name
)

predictions_df["predicted_price_eur_mwh"] = (
    test_predictions
)

predictions_df["prediction_error"] = (
    predictions_df[TARGET]
    - predictions_df["predicted_price_eur_mwh"]
)

predictions_df["absolute_error"] = (
    predictions_df["prediction_error"].abs()
)

predictions_df.to_csv(
    PREDICTIONS_FILE,
    index=False
)

print(
    "Test predictions saved:",
    PREDICTIONS_FILE
)


# ============================================================
# 12. SAVE MODEL
# ============================================================

section("SAVING FINAL MODEL")

joblib.dump(
    final_model,
    MODEL_FILE
)

print("Model saved:", MODEL_FILE)


# ============================================================
# 13. VISUALIZATIONS
# ============================================================

section("GENERATING MODEL EVALUATION FIGURES")

# Figure 1: Validation model comparison.
plot_validation = validation_results.sort_values(
    "MAE"
)

plt.figure(figsize=(10, 6))

plt.bar(
    plot_validation["model"],
    plot_validation["MAE"]
)

plt.title(
    "Validation MAE: Baselines and Machine Learning Models"
)

plt.xlabel("Model")
plt.ylabel("MAE (EUR/MWh)")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "12_validation_model_comparison.png",
    dpi=300
)

plt.close()


# Figure 2: Actual versus predicted test prices.
plt.figure(figsize=(8, 8))

plt.scatter(
    y_test,
    test_predictions,
    alpha=0.25
)

minimum = min(
    float(y_test.min()),
    float(test_predictions.min())
)

maximum = max(
    float(y_test.max()),
    float(test_predictions.max())
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title(
    f"Actual vs Predicted Test Prices: {best_model_name}"
)

plt.xlabel("Actual price (EUR/MWh)")
plt.ylabel("Predicted price (EUR/MWh)")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "13_test_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# Figure 3: Test residual distribution.
residuals = (
    y_test.to_numpy()
    - test_predictions
)

plt.figure(figsize=(10, 6))

plt.hist(
    residuals,
    bins=60
)

plt.axvline(
    0,
    linestyle="--"
)

plt.title(
    "Test Prediction Residual Distribution"
)

plt.xlabel("Actual - Predicted (EUR/MWh)")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "14_test_residual_distribution.png",
    dpi=300
)

plt.close()


# Figure 4: Test MAE comparison.
plt.figure(figsize=(9, 6))

plt.bar(
    test_results["model"],
    test_results["MAE"]
)

plt.title(
    "Final Test MAE: Selected Model and Baselines"
)

plt.xlabel("Model")
plt.ylabel("MAE (EUR/MWh)")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "15_test_model_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. SAVE REPRODUCIBILITY SUMMARY
# ============================================================

summary = {

    "project": "Baltic Power Price Compass",

    "task": "Day-ahead electricity price forecasting",

    "target": TARGET,

    "markets": sorted(
        df["zone"].unique().tolist()
    ),

    "features": FEATURES,

    "training_observations": int(
        len(train)
    ),

    "validation_observations": int(
        len(validation)
    ),

    "test_observations": int(
        len(test)
    ),

    "validation_comparison": (
        validation_results.to_dict(
            orient="records"
        )
    ),

    "selected_model": best_model_name,

    "selection_metric": "Validation MAE",

    "selected_model_validation_metrics": best_row,

    "final_refit_seconds": float(
        refit_seconds
    ),

    "test_metrics": (
        test_results.to_dict(
            orient="records"
        )
    ),

    "test_per_market_metrics": (
        per_market_results.to_dict(
            orient="records"
        )
    ),

    "test_prediction_metrics": selected_metrics,

    "model_file": str(
        MODEL_FILE.relative_to(ROOT)
    ),

    "prediction_file": str(
        PREDICTIONS_FILE.relative_to(ROOT)
    ),

    "methodology": [

        "Chronological train/validation/test split.",

        "Validation MAE selects the machine learning model.",

        "Selected model refitted on training plus validation.",

        "Test data evaluated only after model selection.",

        "Baseline predictions evaluated independently.",

        "Negative and zero electricity prices retained.",

        "MAPE not used because electricity prices may be zero or negative.",

    ],

}

with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 15. FINAL REPORT
# ============================================================

section("SCRIPT 26 COMPLETED")

print("Selected model:", best_model_name)

print(
    "Validation MAE:",
    round(best_row["MAE"], 4)
)

print(
    "Test MAE:",
    round(selected_metrics["MAE"], 4)
)

print(
    "Test RMSE:",
    round(selected_metrics["RMSE"], 4)
)

print(
    "Test R2:",
    round(selected_metrics["R2"], 4)
)

print(
    "Test WAPE:",
    round(selected_metrics["WAPE_percent"], 2),
    "%"
)

print("\nSaved outputs:")

print(MODEL_FILE)
print(VALIDATION_METRICS_FILE)
print(TEST_METRICS_FILE)
print(per_market_file)
print(PREDICTIONS_FILE)
print(SUMMARY_FILE)

print("\nFigures saved in:", FIGURE_DIR)

print("\nAll model training and evaluation steps completed.")
