"""Streamlit dashboard entry point.

This file provides a three page Streamlit app:
1) Research & EDA
2) Model Evaluation
3) Business Dashboard

Notes:
- Uses the workspace default dataset `data/loan_book.csv` by default.
- Model training is disabled in the UI; users can load precomputed predictions
  or a saved model artifact.
"""

from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix

from fnb_dataquest.data import load_data
from fnb_dataquest import eda
from fnb_dataquest import dashboard


st.set_page_config(page_title="Loan Risk Dashboard", layout="wide")


@st.cache_data
def cached_load(path: str) -> pd.DataFrame:
	return load_data(path)


def show_data_overview(df: pd.DataFrame) -> None:
    st.subheader("Data preview")
    display_df = df.astype({c: str for c in df.select_dtypes("object").columns})
    st.write(display_df.head())
    st.write(df.describe(include="all"))


def research_eda_page(df: pd.DataFrame) -> None:
	st.header("Research & EDA")

	cols = [c for c in df.columns if c not in ("applicant_id_hash", "application_date")]
	feature = st.selectbox("Select feature to inspect", options=cols)

	st.markdown("### Target distribution")
	eda.plot_target_distribution(df)
	st.pyplot(plt.gcf())
	plt.clf()

	st.markdown("### IV ranking")
	try:
		eda.plot_iv_ranking(df)
		st.pyplot(plt.gcf())
		plt.clf()
	except Exception as e:
		st.warning(f"Could not compute IV ranking: {e}")

	st.markdown("### Detailed WoE/IV for selected feature")
	try:
		eda.plot_eda_dashboard(df, feature)
		st.pyplot(plt.gcf())
		plt.clf()
	except Exception as e:
		st.warning(f"Could not render WoE/IV plot for {feature}: {e}")

	# Continuous by target
	st.markdown("### Continuous features by target")
	cont_cols = [c for c in df.select_dtypes(include=["number"]).columns if c not in ("default_flag",)]
	if cont_cols:
		f1 = st.selectbox("Feature 1", options=cont_cols, index=0)
		f2 = st.selectbox("Feature 2", options=cont_cols, index=min(1, len(cont_cols)-1))
		try:
			eda.plot_continuous_by_target(df, feature1=f1, feature2=f2)
			st.pyplot(plt.gcf())
			plt.clf()
		except Exception as e:
			st.warning(f"Could not render continuous by target plots: {e}")

	# WoE trends for multiple features
	st.markdown("### WoE trends")
	default_trend_feats = [c for c in ["credit_utilisation_pct", "num_hard_inquiries_6mo", "annual_income", "interest_rate"] if c in df.columns]
	trend_feats = st.multiselect("Select features for WoE trends", options=[c for c in cols], default=default_trend_feats)
	if trend_feats:
		try:
			eda.plot_woe_trends(df, features=trend_feats)
			st.pyplot(plt.gcf())
			plt.clf()
		except Exception as e:
			st.warning(f"Could not render WoE trends: {e}")


def model_evaluation_page(predictions: Optional[pd.DataFrame]) -> None:
	st.header("Model Evaluation")
	st.info("Model training is disabled in the UI. Upload predictions or a saved model.")

	# Allow quick clearing of uploaded predictions and derived metrics
	if st.button("Clear uploaded predictions and metrics", key="clear_preds_eval"):
		for k in ("predictions", "business_metrics"):
			st.session_state.pop(k, None)
		st.success("Cleared predictions and business metrics from session.")
		try:
			st.experimental_rerun()
		except Exception:
			# If rerun cannot be performed in this execution context, ignore
			pass

	if predictions is None:
		st.warning("No predictions loaded. Upload a CSV with columns 'y_true' and 'y_pred'.")
		uploaded = st.file_uploader("Upload predictions CSV", type=["csv"])
		if uploaded is not None:
			try:
				predictions = pd.read_csv(uploaded)
				st.success("Predictions loaded")
				st.session_state["predictions"] = predictions
			except Exception as e:
				st.error(f"Failed to read uploaded file: {e}")

	if predictions is not None:
		if "y_true" in predictions.columns and "y_pred" in predictions.columns:
			y_true = predictions["y_true"]
			y_pred = predictions["y_pred"]

			st.subheader("Predicted probability separation")
			try:
				eda.plot_predicted_probability_distribution(y_true, y_pred)
				st.pyplot(plt.gcf())
				plt.clf()
			except Exception as e:
				st.warning(f"Could not render probability distribution: {e}")

			st.subheader("Gain and Lift")
			try:
				eda.plot_gain_lift(y_true, y_pred)
				st.pyplot(plt.gcf())
				plt.clf()
			except Exception as e:
				st.warning(f"Could not render gain/lift: {e}")

			st.subheader("Model metrics")
			try:
				auc = roc_auc_score(y_true, y_pred)
				st.metric("ROC AUC", f"{auc:.4f}")

				# default threshold metrics at 0.5
				preds = (y_pred >= 0.5).astype(int)
				prec = precision_score(y_true, preds, zero_division=0)
				rec = recall_score(y_true, preds)
				f1 = f1_score(y_true, preds, zero_division=0)
				cm = confusion_matrix(y_true, preds)

				st.write("Precision", f"{prec:.4f}")
				st.write("Recall", f"{rec:.4f}")
				st.write("F1", f"{f1:.4f}")
				st.write("Confusion matrix")
				st.write(cm)

				st.subheader("Compute business metrics")
				metrics_df = dashboard.compute_business_metrics(y_true.values, y_pred.values)
				st.dataframe(metrics_df)
				st.session_state["business_metrics"] = metrics_df

				# Allow downloading the full business metrics table
				try:
					csv_bytes = metrics_df.to_csv(index=False).encode("utf-8")
					st.download_button("Download business metrics CSV", data=csv_bytes, file_name="business_metrics.csv", mime="text/csv")
				except Exception:
					# If download button isn't available or fails, just ignore
					pass

				# Quick threshold preview inside the evaluation page
				st.subheader("Threshold preview")
				try:
					thr = st.slider("Preview threshold", 0.0, 1.0, 0.5, 0.01, key="eval_preview_threshold")
					row = metrics_df.iloc[(metrics_df['Threshold'] - thr).abs().argsort()[:1]].iloc[0]
					summary_df = pd.DataFrame({
						'Metric': ['Approved Loans', 'Approval Rate (%)', 'Portfolio Default Rate (%)', 'Precision (Default Detection)', 'Recall (Default Detection)', 'F1-Score'],
						'Value': [
							int(row['Approved Volume']),
							f"{row['Approval Rate']*100:.2f}%",
							f"{row['Default Rate (Risk)']*100:.2f}%",
							f"{row['Precision']:.4f}",
							f"{row['Recall']:.4f}",
							f"{row['F1']:.4f}"
						]
					})
					st.table(summary_df)
				except Exception as e:
					st.warning(f"Could not compute threshold preview: {e}")
			except Exception as e:
				st.warning(f"Could not compute model/business metrics: {e}")
		else:
			st.error("Uploaded predictions CSV must contain 'y_true' and 'y_pred' columns.")


def business_dashboard_page() -> None:
	st.header("Business Dashboard")

	metrics_df = st.session_state.get("business_metrics")
	if metrics_df is None:
		st.warning("No business metrics available. Load predictions on the Model Evaluation page first.")
		return

	threshold = st.slider("Select rejection threshold (predicted probability)", 0.0, 1.0, 0.5, 0.01)
	st.write("Selected threshold:", threshold)

	try:
		# find nearest threshold row and display summary
		row = metrics_df.iloc[(metrics_df['Threshold'] - threshold).abs().argsort()[:1]].iloc[0]

		summary_df = pd.DataFrame({
			'Metric': ['Approved Loans', 'Approval Rate (%)', 'Portfolio Default Rate (%)', 'Precision (Default Detection)', 'Recall (Default Detection)', 'F1-Score'],
			'Value': [
				int(row['Approved Volume']),
				f"{row['Approval Rate']*100:.2f}%",
				f"{row['Default Rate (Risk)']*100:.2f}%",
				f"{row['Precision']:.4f}",
				f"{row['Recall']:.4f}",
				f"{row['F1']:.4f}"
			]
		})

		st.subheader("Portfolio summary at selected threshold")
		st.table(summary_df)

		# Plot risk-volume curve from metrics_df
		fig, ax = plt.subplots(figsize=(10, 5))
		ax.plot(metrics_df['Approval Rate'], metrics_df['Default Rate (Risk)'], marker='o', color='darkblue')
		ax.axhline(y=0.05, color='red', linestyle='--')
		ax.scatter(row['Approval Rate'], row['Default Rate (Risk)'], color='green', s=100, zorder=5)
		ax.set_title('Risk-Volume Curve')
		ax.set_xlabel('Approval Rate (Volume)')
		ax.set_ylabel('Observed Default Rate in Approved Portfolio')
		ax.grid(True, alpha=0.3)
		st.pyplot(fig)
		plt.clf()
	except Exception as e:
		st.warning(f"Could not update dashboard summary: {e}")

	st.markdown("### Regional risk")
	try:
		# attempt to read original dataframe from session to produce regional risk
		df = st.session_state.get("loaded_df")
		if df is not None and "region" in df.columns:
			eda.plot_regional_risk(df)
			st.pyplot(plt.gcf())
			plt.clf()
		else:
			st.info("Original data not available or missing 'region' column.")
	except Exception as e:
		st.warning(f"Could not render regional risk: {e}")


def main() -> None:
	st.title("Loan Risk Dashboard")

	with st.sidebar:
		st.header("Configuration")
		data_path = st.text_input("Dataset path", value="data/loan_book.csv")
		page = st.radio("Page", ["Research & EDA", "Model Evaluation", "Business Dashboard"], index=0)

		# Global reset control to clear predictions/business metrics and reload
		if st.button("Clear predictions & business metrics"):
			for k in ("predictions", "business_metrics", "loaded_df", "filtered_df"):
				st.session_state.pop(k, None)
			st.success("Cleared predictions, metrics and loaded data from session.")
			try:
				st.experimental_rerun()
			except Exception:
				# If rerun cannot be performed (import-time or other context), ignore
				pass


	# Load data
	df = None
	try:
		if os.path.exists(data_path):
			df = cached_load(data_path)
			st.session_state["loaded_df"] = df
		else:
			st.warning(f"Dataset not found at {data_path}. Please adjust the path.")
	except Exception as e:
		st.error(f"Failed to load data: {e}")

	if df is not None:
		show_data_overview(df)

		# Sidebar filters that depend on the loaded dataframe
		st.sidebar.markdown("### Filters")
		max_n = len(df)
		min_sample = 100 if max_n >= 100 else 1
		sample_n = st.sidebar.slider("Sample size", min_value=min_sample, max_value=max_n, value=min(max_n, 5000), step=max(1, max_n // 50))

		if "region" in df.columns:
			regions = st.sidebar.multiselect("Region filter", options=sorted(df["region"].dropna().unique()), default=sorted(df["region"].dropna().unique()))
		else:
			regions = None

		# Apply filters
		filtered = df
		if regions:
			filtered = filtered[filtered["region"].isin(regions)]
		if sample_n and sample_n < len(filtered):
			filtered = filtered.sample(n=sample_n, random_state=42)

		st.session_state["filtered_df"] = filtered
	else:
		st.session_state.pop("filtered_df", None)

	# Predictions object is optional; user may upload on Model Evaluation page
	predictions = st.session_state.get("predictions")

	# Avoid evaluating a DataFrame's truth value; prefer explicit None check
	df_for_pages = st.session_state.get("filtered_df", df)

	if page == "Research & EDA":
		if df_for_pages is None:
			st.warning("Load dataset to use Research & EDA page.")
		else:
			research_eda_page(df_for_pages)
	elif page == "Model Evaluation":
		model_evaluation_page(predictions)
	elif page == "Business Dashboard":
		business_dashboard_page()


main()

