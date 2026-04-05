"""
Train an XGBoost regressor to predict Simulated_Championship_Points.

Uses data/f1_2026_synthetic_500.csv, saves models/f1_xgb_model.json and
plots/f1_xgb_feature_importance.png. Hold-out metrics are computed before the
final model is refit on the full dataset for export.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "f1_2026_synthetic_500.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "f1_xgb_model.json"
PLOT_PATH = PROJECT_ROOT / "plots" / "f1_xgb_feature_importance.png"
HOLDOUT_CSV = PROJECT_ROOT / "data" / "f1_xgb_holdout_predictions.csv"

BASE_NUMERIC = [
    "Historical_Success_Weight",
    "PU_Reliability_Index",
    "MGU_K_Recovery_Efficiency",
    "Active_Aero_Adaptation_Score",
    "Weight_Over_Minimum_kg",
    "Wind_Tunnel_Hours_Used",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    wom = out["Weight_Over_Minimum_kg"].to_numpy(dtype=float)
    denom = np.maximum(wom, 1e-6)
    out["Power_Weight_Ratio"] = out["MGU_K_Recovery_Efficiency"] / denom
    out["Aero_Utilization"] = (
        out["Active_Aero_Adaptation_Score"] * out["Wind_Tunnel_Hours_Used"]
    )
    out["Reliability_Risk"] = 1.0 - out["PU_Reliability_Index"]
    return out


def build_pipeline() -> Pipeline:
    feature_cols = BASE_NUMERIC + [
        "Power_Weight_Ratio",
        "Aero_Utilization",
        "Reliability_Risk",
    ]
    pre = ColumnTransformer(
        [("scale", StandardScaler(), feature_cols)],
        remainder="drop",
    )
    xgb = XGBRegressor(
        objective="reg:squarederror",
        random_state=2026,
        n_jobs=-1,
        tree_method="hist",
    )
    return Pipeline([("prep", pre), ("model", xgb)])


def main() -> None:
    (PROJECT_ROOT / "models").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "plots").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df = add_engineered_features(df)

    feature_cols = BASE_NUMERIC + [
        "Power_Weight_Ratio",
        "Aero_Utilization",
        "Reliability_Risk",
    ]
    X = df[feature_cols].reset_index(drop=True)
    y = df["Simulated_Championship_Points"].reset_index(drop=True)
    meta = df[["Team_Name", "Scenario_ID"]].reset_index(drop=True)

    X_train, X_test, y_train, y_test, _meta_train, meta_test = train_test_split(
        X, y, meta, test_size=0.2, random_state=2026
    )

    pipe = build_pipeline()
    param_distributions = {
        "model__n_estimators": randint(100, 1001),
        "model__max_depth": randint(3, 11),
        "model__learning_rate": uniform(0.01, 0.09),
        "model__subsample": uniform(0.7, 0.2),
        "model__colsample_bytree": uniform(0.7, 0.2),
    }
    scoring = {"r2": "r2", "neg_mae": "neg_mean_absolute_error"}
    n_iter = int(os.environ.get("F1_XGB_N_ITER", "80"))

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        refit="r2",
        cv=5,
        random_state=2026,
        n_jobs=-1,
        verbose=1,
        return_train_score=False,
    )
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)

    r2_test = r2_score(y_test, y_pred)
    mae_test = mean_absolute_error(y_test, y_pred)
    rmse_test = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    evs_test = explained_variance_score(y_test, y_pred)

    pred_int = np.rint(y_pred).astype(int)
    holdout_report = pd.DataFrame(
        {
            "Team_Name": meta_test["Team_Name"].values,
            "Scenario_ID": meta_test["Scenario_ID"].values,
            "Actual_Points": y_test.values.astype(int),
            "Predicted_Points": pred_int,
            "Error": (y_test.values - pred_int).astype(int),
            "Abs_Error": np.abs(y_test.values - pred_int).astype(int),
        }
    )
    holdout_report = holdout_report.sort_values(
        ["Team_Name", "Scenario_ID"]
    ).reset_index(drop=True)
    holdout_report.to_csv(HOLDOUT_CSV, index=False)

    bi = search.best_index_
    r2_cv = search.cv_results_["mean_test_r2"][bi]
    mae_cv = -search.cv_results_["mean_test_neg_mae"][bi]

    final_pipe = clone(search.best_estimator_)
    final_pipe.fit(X, y)
    final_pipe.named_steps["model"].save_model(str(MODEL_PATH))

    importances = final_pipe.named_steps["model"].feature_importances_
    fig, ax = plt.subplots(figsize=(10, 6))
    order = np.argsort(importances)
    ax.barh(np.array(feature_cols)[order], importances[order], color="#1e3a5f")
    ax.set_xlabel("Feature importance (XGBoost)")
    ax.set_title("F1 2026 synthetic data: XGBoost feature importance")
    plt.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close()

    print("--- Best hyperparameters (5-fold CV, refit = maximize R^2) ---")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")
    print(f"\nCV mean R^2 (5-fold):  {r2_cv:.6f}")
    print(f"CV mean MAE (5-fold):   {mae_cv:.4f} points")

    print("\n--- Hold-out accuracy (20% test set) ---")
    print(f"  R^2 (coefficient of determination): {r2_test:.6f}")
    print(f"  Explained variance score:             {evs_test:.6f}")
    print(f"  MAE (mean absolute error):            {mae_test:.4f} points")
    print(f"  RMSE (root mean squared error):       {rmse_test:.4f} points")

    print("\n--- Hold-out predictions (actual vs predicted) ---")
    with pd.option_context("display.max_rows", 120, "display.width", 120):
        print(holdout_report.to_string(index=False))

    print(f"\nHold-out table saved -> {HOLDOUT_CSV}")
    print(f"Feature importance plot -> {PLOT_PATH}")
    print(f"XGBoost model (trained on full data) -> {MODEL_PATH}")
    print(
        "\nNote: f1_xgb_model.json expects the same 9 scaled features as in "
        "train_model.py (use the fitted StandardScaler from the full pipeline)."
    )


if __name__ == "__main__":
    main()
