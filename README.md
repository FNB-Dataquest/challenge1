# DataQuest 2026 — Building Interpretable Credit Models

A Streamlit application for exploratory data analysis, logistic regression modelling, and business decision support for consumer credit risk. Built for the 2026 FNB DataQuest hackathon.

## Project Overview

- **Dataset:** 120,960 loan applications, 26 features, ~15.4% default rate (simulated loan book)
- **Model:** Logistic regression with WoE encoding — 5 iterative versions reaching AUC 0.7907
- **App:** 3-page Streamlit dashboard (EDA → Model Evaluation → Business Dashboard)
- **Specification ceiling:** LightGBM AUC 0.82 (reference only — final model must be logistic regression)

## How to Reproduce

### 1. Environment setup

https://docs.astral.sh/uv/getting-started/installation/ 

```bash
pip install uv # brew install uv on macOS/Linux
uv venv
source .venv/bin/activate # activate.fish/activate.zsh if different shell
uv sync
```

### 2. Run the dashboard app

```bash
streamlit run src/fnb_dataquest/app.py
```

The app auto-generates predictions on startup. Pages:
- **EDA:** Interactive feature exploration, WoE/IV, outlier analysis, monotonicity checks
- **Model Evaluation:** AUC history, gain/lift, scorecard, coefficients, final equation
- **Business Dashboard:** Threshold analysis, risk-volume curve, profit optimisation

### 3. Precompute predictions (optional)

```bash
python scripts/generate_predictions.py
```

Saves `data/predictions.csv` with columns: applicant_id_hash, y_true, y_pred.

### 4. Reproduce model training

The `train_model()` function in `src/fnb_dataquest/model.py` runs all 5 iterations sequentially and returns the final model. The AUC history tracks: v1 (baseline WoE) → v2 (extended features) → v3 (refined WoE) → v4 (interactions) → v5 (L1 optimised).

## Model Performance

| Version | AUC | Gini | Key Change |
|---|---|---|---|
| v1: Baseline WoE | 0.5933 | 0.1866 | WoE on 9 raw features |
| v2: Extended | 0.7640 | 0.5280 | 11 features + balanced class weights |
| v3: Refined | 0.7872 | 0.5743 | Smoothed WoE + L2 regularisation |
| v4: Interactions | 0.7884 | 0.5768 | util×rate, DTI×loan interactions |
| v5: Optimised | **0.7907** | **0.5813** | L1 regularisation, adaptive binning |

Final model closes 93% of the gap from baseline (0.68) to the LightGBM ceiling (0.82).

## Key Files Reference

| File | Purpose |
|---|---|
| `src/fnb_dataquest/app.py` | Streamlit entry point — sidebar, pages, plot wiring |
| `src/fnb_dataquest/eda.py` | WoE/IV calculations, EDA plots, outlier detection, monotonicity scoring |
| `src/fnb_dataquest/dashboard.py` | Business metrics over 50 thresholds, profit simulation, portfolio summary |
| `src/fnb_dataquest/features.py` | 3 feature lists, WoE mapping, quantile binning |
| `src/fnb_dataquest/model.py` | 5-iteration training pipeline, feature importance, scorecard, coefficient extraction |
| `scripts/generate_predictions.py` | Precomputation script for test predictions |

## Requirements

- Python ≥ 3.11
- See `pyproject.toml` for full dependency list
