# Loan Risk Dashboard

This repository contains a Streamlit application for exploratory data analysis and business reporting for a simple credit risk dataset. The app supports target analysis, Weight of Evidence and Information Value calculations, model evaluation plots, and a business dashboard for threshold analysis.

## Key files
- `src/fnb_dataquest/app.py`: Streamlit entry point. This file wires the sidebar, pages and plots.
- `src/fnb_dataquest/eda.py`: EDA plotting functions and WoE/IV calculations.
- `src/fnb_dataquest/dashboard.py`: Business metrics and threshold calculations.
- `data/loan_book.csv`: Default dataset used by the app.
- `pyproject.toml`: Python packages required to run the app.

## Requirements
The project targets Python 3.11 or later. Install the dependencies listed in `pyproject.toml`.

## Run locally
Create and activate a virtual environment then install dependencies and run Streamlit.

```bash
brew install uv # or pip install uv
uv venv 
source .venv/bin/activate
uv sync
streamlit run src/fnb_dataquest/app.py
```
