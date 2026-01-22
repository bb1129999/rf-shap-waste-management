# -*- coding: utf-8 -*-
"""
Train RandomForestRegressor models (bacterial & fungal) with GridSearchCV and compute SHAP values.

Protocol aligned with Table S8:
- Task: regression to predict bioaerosol concentration from environmental factors
- Model: tree-based ensemble regressor (RandomForest, scikit-learn)
- Predictors: T, RH, W, UV
- Hyperparameter tuning: grid search over n_estimators, max_depth, min_samples_split,
  min_samples_leaf, max_features
- Model selection: mean cross-validated R^2 (primary) and RMSE (secondary)
- Cross-validation: 5-fold, shuffled splits, fixed seed
- Final training for SHAP: refit selected model on full dataset, compute SHAP values
- SHAP method: TreeExplainer, training set as background, explain raw predictions,
  summarize importance as mean(|SHAP|)

Outputs (saved to outdir):
- best_params_bacterial.json / best_params_fungal.json
- cv_scores_bacterial.json / cv_scores_fungal.json
- shap_bacterial.npy / shap_fungal.npy
- X_features.csv  (features used for SHAP plotting)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GridSearchCV

import shap


RANDOM_STATE = 42

PARAM_GRID = {
    "n_estimators": [200, 500, 800],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 1.0],
}


def fit_select_refit(X: pd.DataFrame, y: np.ndarray, target_name: str):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    base_model = RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    scoring = {
        "R2": "r2",
        "RMSE": "neg_root_mean_squared_error",
    }

    grid = GridSearchCV(
        estimator=base_model,
        param_grid=PARAM_GRID,
        scoring=scoring,
        refit="R2",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=False,
    )
    grid.fit(X, y)

    best_idx = grid.best_index_
    best_cv_r2 = float(grid.cv_results_["mean_test_R2"][best_idx])
    best_cv_rmse = float(-grid.cv_results_["mean_test_RMSE"][best_idx])  # negate back

    cv_scores = {
        "mean_cv_r2": best_cv_r2,
        "mean_cv_rmse": best_cv_rmse,
        "cv_folds": 5,
        "shuffle": True,
        "random_state": RANDOM_STATE,
        "selection_primary": "R2",
        "selection_secondary": "RMSE",
    }

    best_model = grid.best_estimator_
    # final training for SHAP
    best_model.fit(X, y)

    print(f"\n[{target_name}] Best params: {grid.best_params_}")
    print(f"[{target_name}] Mean CV R2:   {best_cv_r2:.4f}")
    print(f"[{target_name}] Mean CV RMSE: {best_cv_rmse:.4f}")

    return best_model, grid.best_params_, cv_scores


def compute_shap(best_model, X_background: pd.DataFrame, X_explain: pd.DataFrame):
    explainer = shap.TreeExplainer(best_model, data=X_background)
    shap_values = explainer.shap_values(X_explain)  # regression: (n_samples, n_features)
    base_value = explainer.expected_value
    return np.asarray(shap_values), base_value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with columns: T,RH,W,UV,bacterial,fungal")
    ap.add_argument("--outdir", default="outputs", help="Output directory")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)

    feature_cols = ["T", "RH", "W", "UV"]
    target_bac = "bacterial"
    target_fun = "fungal"

    missing = [c for c in feature_cols + [target_bac, target_fun] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    X = df[feature_cols].copy()
    y_bac = df[target_bac].to_numpy()
    y_fun = df[target_fun].to_numpy()

    X.to_csv(outdir / "X_features.csv", index=False)

    model_bac, params_bac, cv_bac = fit_select_refit(X, y_bac, "Bacterial")
    model_fun, params_fun, cv_fun = fit_select_refit(X, y_fun, "Fungal")

    shap_bac, base_bac = compute_shap(model_bac, X, X)
    shap_fun, base_fun = compute_shap(model_fun, X, X)

    np.save(outdir / "shap_bacterial.npy", shap_bac)
    np.save(outdir / "shap_fungal.npy", shap_fun)

    with open(outdir / "best_params_bacterial.json", "w", encoding="utf-8") as f:
        json.dump(params_bac, f, indent=2)
    with open(outdir / "best_params_fungal.json", "w", encoding="utf-8") as f:
        json.dump(params_fun, f, indent=2)

    with open(outdir / "cv_scores_bacterial.json", "w", encoding="utf-8") as f:
        json.dump(cv_bac, f, indent=2)
    with open(outdir / "cv_scores_fungal.json", "w", encoding="utf-8") as f:
        json.dump(cv_fun, f, indent=2)

    repro = {
        "random_state": RANDOM_STATE,
        "python": None,
        "scikit_learn": None,
        "shap": None,
    }
    try:
        import platform, sklearn
        repro["python"] = platform.python_version()
        repro["scikit_learn"] = sklearn.__version__
        repro["shap"] = shap.__version__
    except Exception:
        pass

    with open(outdir / "reproducibility.json", "w", encoding="utf-8") as f:
        json.dump(repro, f, indent=2)

    print("\nSaved outputs to:", outdir.resolve())


if __name__ == "__main__":
    main()
