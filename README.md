# Loan Risk Dashboard

This repository contains a Streamlit application for exploratory data analysis and business reporting for a simple credit risk dataset. The app supports target analysis, Weight of Evidence and Information Value calculations, model evaluation plots, and a business dashboard for threshold analysis.

This README explains how to run the app locally and how to deploy it to Streamlit Community Cloud.

## Key files
- `src/fnb_dataquest/app.py`: Streamlit entry point. This file wires the sidebar, pages and plots.
- `src/fnb_dataquest/eda.py`: EDA plotting functions and WoE/IV calculations.
- `src/fnb_dataquest/dashboard.py`: Business metrics and threshold calculations.
- `data/loan_book.csv`: Default dataset used by the app.
- `requirements.txt`: Python packages required to run the app.

## Requirements
The project targets Python 3.11 or later. Install the dependencies listed in `requirements.txt`.

## Run locally
Create and activate a virtual environment then install dependencies and run Streamlit.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run src/fnb_dataquest/app.py
```

If you have already installed the project in editable mode you can still run the command above from the repository root.

## Deploy to Streamlit Community Cloud
1. Push your repository to GitHub.
2. Open https://streamlit.io/cloud and sign in with your GitHub account.
3. Create a new app and select this repository.
4. Set the main file path to `src/fnb_dataquest/app.py`.
5. Ensure the app uses a recent Python runtime. Streamlit Cloud will respect the packages in `requirements.txt`.
6. Deploy the app. Streamlit Cloud will install the dependencies and start the app.

Notes for Cloud deployment
- If your app needs a different port or headless server settings you can create a `.streamlit/config.toml` file. A minimal example is shown below. This file is optional for Streamlit Cloud.

```toml
[server]
headless = true
enableCORS = false
port = 8501
```

## How the EDA works
- Target distribution. Shows counts and percentages of the `default_flag` target. Useful for checking class imbalance.
- IV ranking. Ranks features by Information Value. Numeric features are binned using quantiles. IV helps prioritise features for modelling.
- WoE detail. For a selected feature the app shows bin counts and the Weight of Evidence per bin. This supports manual binning and scorecard decisions.
- WoE trends. Line plots of WoE across bins for multiple features. Helps check monotonicity and stability.
- Continuous feature plots. Boxplots of continuous variables split by the target. One axis may be log scaled for skewed data.

## Troubleshooting
- If the app fails to start locally check that you are running the correct Python interpreter and that the virtual environment is activated.
- If imports fail ensure you installed the packages from `requirements.txt` inside the venv.
- If the web UI shows errors about missing files check that `data/loan_book.csv` is present or update the dataset path in the sidebar.

## Next steps and alternatives
- Optionally add a `Dockerfile` for containerised deployment if you prefer another provider such as Render or a self hosted service.
- If you want I can add a `Dockerfile` and a small CI workflow to build and push the image.

## Contact
If you need more help deploying the app or tailoring the plots for a presentation let me know.
### Setup

```
brew install uv
uv venv 
source .venv/bin/activate
uv sync
```
