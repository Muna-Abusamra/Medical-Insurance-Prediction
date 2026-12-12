"""
Final Regression Evaluation
---------------------------
Trains the four required regression models on train.csv and evaluates each
model once on test.csv.

Required files in the same folder:
    train.csv
    test.csv

Run:
    python evaluate_regression.py

Outputs:
    regression_outputs/
        models/
            decision_tree.joblib
            random_forest.joblib
            xgboost.joblib
            svm_svr.joblib
        plots/
            *_predicted_vs_actual.png
            *_residuals.png
            *_feature_importance.png   (tree-based models only)
        regression_metrics.csv
        regression_test_predictions.csv
        feature_importance.csv
"""

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from xgboost import XGBRegressor


# -------------------- Configuration --------------------

RANDOM_STATE = 42

NUM_FEATURES = ["age", "bmi", "children"]
CAT_FEATURES = ["gender", "smoker", "region"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "charges"

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.csv"
TEST_PATH = BASE_DIR / "test.csv"

OUTPUT_DIR = BASE_DIR / "regression_outputs"
MODELS_DIR = OUTPUT_DIR / "models"
PLOTS_DIR = OUTPUT_DIR / "plots"

for folder in (OUTPUT_DIR, MODELS_DIR, PLOTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)


# -------------------- Load and validate data --------------------

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Could not find: {TRAIN_PATH}")
if not TEST_PATH.exists():
    raise FileNotFoundError(f"Could not find: {TEST_PATH}")

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

required_columns = FEATURES + [TARGET]

for file_name, df in (("train.csv", train), ("test.csv", test)):
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{file_name} is missing columns: {missing}")

X_train = train[FEATURES].copy()
y_train = train[TARGET].copy()

X_test = test[FEATURES].copy()
y_test = test[TARGET].copy()

print("=" * 65)
print("TRAINING DATA:", X_train.shape)
print("TEST DATA:    ", X_test.shape)
print("=" * 65)


# -------------------- Preprocessing --------------------

def make_preprocessor():
    """
    A fresh preprocessor is created for each model.
    It is fitted only on training data through the Pipeline.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, NUM_FEATURES),
        ("cat", categorical_pipeline, CAT_FEATURES),
    ])


# -------------------- Models and best CV parameters --------------------

models = {
    "Decision Tree": DecisionTreeRegressor(
        max_depth=7,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
    ),

    "Random Forest": RandomForestRegressor(
        max_depth=5,
        min_samples_leaf=1,
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),

    "XGBoost": XGBRegressor(
        learning_rate=0.05,
        max_depth=3,
        n_estimators=100,
        random_state=RANDOM_STATE,
        objective="reg:squarederror",
        n_jobs=-1,
    ),

    "SVM (SVR)": SVR(
        C=100000,
        gamma=0.01,
        kernel="rbf",
    ),
}


# -------------------- Train and evaluate exactly once --------------------

metrics_rows = []
prediction_columns = {"Actual charges": y_test.to_numpy()}
importance_rows = []

for model_name, estimator in models.items():
    print(f"\nTraining {model_name}...")

    pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", estimator),
    ])

    # Fit only on the training set.
    pipeline.fit(X_train, y_train)

    # One final prediction call on the held-out test set for this model.
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    metrics_rows.append({
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    })

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )

    # Save the complete preprocessing + model pipeline.
    model_path = MODELS_DIR / f"{safe_name}.joblib"
    joblib.dump(pipeline, model_path)

    prediction_columns[f"{model_name} prediction"] = y_pred
    residuals = y_test.to_numpy() - y_pred

    # Predicted vs Actual plot.
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, y_pred, alpha=0.65)
    min_value = min(float(y_test.min()), float(np.min(y_pred)))
    max_value = max(float(y_test.max()), float(np.max(y_pred)))
    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Perfect prediction",
    )
    plt.xlabel("Actual charges")
    plt.ylabel("Predicted charges")
    plt.title(f"{model_name} - Predicted vs Actual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{safe_name}_predicted_vs_actual.png", dpi=150)
    plt.close()

    # Residuals plot: residuals against predicted values.
    plt.figure(figsize=(7, 6))
    plt.scatter(y_pred, residuals, alpha=0.65)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted charges")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.title(f"{model_name} - Residuals")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{safe_name}_residuals.png", dpi=150)
    plt.close()

    # Native feature importance is available for tree-based models.
    fitted_model = pipeline.named_steps["model"]
    if hasattr(fitted_model, "feature_importances_"):
        feature_names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        importances = fitted_model.feature_importances_

        for feature_name, importance in zip(feature_names, importances):
            importance_rows.append({
                "Model": model_name,
                "Feature": feature_name,
                "Importance": float(importance),
            })

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances,
        }).sort_values("Importance", ascending=True)

        plt.figure(figsize=(9, 6))
        plt.barh(
            importance_df["Feature"],
            importance_df["Importance"],
        )
        plt.xlabel("Feature importance")
        plt.ylabel("Feature")
        plt.title(f"{model_name} - Feature Importance")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"{safe_name}_feature_importance.png", dpi=150)
        plt.close()

    print(
        f"{model_name}: "
        f"MAE={mae:.2f} | MSE={mse:.2f} | "
        f"RMSE={rmse:.2f} | R2={r2:.4f}"
    )
    print(f"Saved model: {model_path}")


# -------------------- Save comparison tables --------------------

metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE")
metrics_path = OUTPUT_DIR / "regression_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

predictions_df = pd.DataFrame(prediction_columns)
predictions_path = OUTPUT_DIR / "regression_test_predictions.csv"
predictions_df.to_csv(predictions_path, index=False)

if importance_rows:
    importance_df = pd.DataFrame(importance_rows)
    importance_path = OUTPUT_DIR / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    print(f"\nSaved feature importance: {importance_path}")

print("\n" + "=" * 65)
print("FINAL REGRESSION TEST COMPARISON (sorted by RMSE)")
print(metrics_df.round(3).to_string(index=False))
print("=" * 65)

print(f"\nAll outputs saved inside: {OUTPUT_DIR}")
print("Note: SVR with an RBF kernel has no native feature_importances_.")
print("Feature-importance plots/CSV entries are therefore produced for")
print("Decision Tree, Random Forest, and XGBoost only.")
