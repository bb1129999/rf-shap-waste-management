# Random Forest + SHAP code (Fig. S8)

This repository contains the Python code used to train RandomForest regression models and compute SHAP values (TreeExplainer) to reproduce the SHAP summary plots (beeswarm) and mean(|SHAP|) bar plots shown in Fig. S8 of the manuscript submitted to *Waste Management*.

## What it does
- Model: `RandomForestRegressor` (scikit-learn)
- Predictors (X): Temperature (T), Relative Humidity (RH), Wind speed (W), UV intensity (UV)
- Targets (y): bacterial concentration and fungal concentration (trained separately)
- Hyperparameter tuning: Grid search over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`
- Cross-validation: 5-fold CV (`shuffle=True`, `random_state=42`)
- Selection: mean CV R² (primary), RMSE (secondary)
- SHAP: `shap.TreeExplainer` using the training set as the background dataset; feature importance summarized as mean absolute SHAP value across all samples.

## Files
- `train_and_shap.py` — trains/tunes models and computes SHAP values, saving them to `outputs/`
- `plot_figS8.py` — reproduces the 2×2 panel figure (beeswarm + bar for both targets)

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Data
Prepare a CSV file (example: `data.csv`) that contains:
- Feature columns: `T`, `RH`, `W`, `UV`
- Target columns: `bacterial`, `fungal`

Example header:
```
T,RH,W,UV,bacterial,fungal
```

## Run
```bash
python train_and_shap.py --data data.csv --outdir outputs
python plot_figS8.py --indir outputs --savefig Fig_S8.png
```

> Note: exact numeric outputs can vary slightly across platforms / library versions, but overall patterns and feature rankings should be robust.
