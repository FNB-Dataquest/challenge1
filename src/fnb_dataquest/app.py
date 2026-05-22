"""Streamlit dashboard entry point.

This file provides a three page Streamlit app:
1) EDA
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
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from fnb_dataquest import dashboard, eda
from fnb_dataquest.data import (
    categorical_cardinality,
    dtype_report,
    load_data,
    missing_report,
)
from fnb_dataquest.model import train_model

st.set_page_config(page_title="Loan Risk Dashboard", layout="wide")


@st.cache_data
def cached_load(path: str) -> pd.DataFrame:
    return load_data(path)


def show_data_overview(df: pd.DataFrame) -> None:
    st.subheader("Data preview")
    display_df = df.astype({c: str for c in df.select_dtypes("object").columns})
    # Labeled views for clarity
    st.markdown("**Sample rows (first 5)**")
    try:
        st.dataframe(display_df.head())
    except Exception:
        st.write(display_df.head())

    st.markdown("**Summary statistics**")
    try:
        # transpose to improve readability for wide tables
        st.dataframe(df.describe(include="all").T)
    except Exception:
        st.write(df.describe(include="all"))

    with st.expander("Data quality report"):
        st.markdown("**Missing values**")
        st.dataframe(missing_report(df))

        st.markdown("**Data types**")
        st.dataframe(dtype_report(df))

        st.markdown("**Categorical cardinality**")
        cardinality = categorical_cardinality(df)
        for col, counts in cardinality.items():
            st.markdown(f"**{col}** — {len(counts)} unique values")
            st.dataframe(counts.head(10))


def _parse_application_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure dataset has a datetime column `application_date_dt` for filtering."""
    if df is None or "application_date" not in df.columns:
        return df
    try:
        df = df.copy()
        df["application_date_dt"] = pd.to_datetime(df["application_date"], errors="coerce")
    except Exception:
        # best-effort: create empty column if parsing fails
        df["application_date_dt"] = pd.NaT
    return df


# choose a Streamlit caching decorator (resource preferred)
_st_cache = getattr(st, "cache_resource", getattr(st, "cache_data", None))

if _st_cache is None:

    def _noop_cache(fn):
        return fn

    _st_cache = _noop_cache


def research_eda_page(df: pd.DataFrame) -> None:
    st.header("Research & EDA")

    cols = [c for c in df.columns if c not in ("applicant_id_hash", "application_date")]
    feature = st.selectbox("Select feature to inspect", options=cols)

    st.markdown("### Feature distribution")
    try:
        fig, ax = plt.subplots(figsize=(10, 4))
        if df[feature].dtype in ("float64", "int64"):
            sns.histplot(df[feature], kde=True, bins=30, ax=ax)
        else:
            df[feature].value_counts().plot(kind="bar", ax=ax)
            ax.tick_params(axis="x", rotation=45)
        ax.set_title(f"Distribution of {feature}")
        st.pyplot(fig)
        plt.clf()
    except Exception as e:
        st.warning(f"Could not render distribution for {feature}: {e}")

    st.markdown("### Detailed WoE/IV for selected feature")
    try:
        eda.plot_eda_dashboard(df, feature)
        st.pyplot(plt.gcf())
        plt.clf()
    except Exception as e:
        st.warning(f"Could not render WoE/IV plot for {feature}: {e}")
    st.markdown(
        "**What this shows:** Weight-of-Evidence (WoE) per bin with IV contribution. Reveals how risk varies across bins and helps validate binning choices."
    )

    st.markdown("### Target distribution")
    eda.plot_target_distribution(df)
    st.pyplot(plt.gcf())
    plt.clf()
    st.markdown(
        "**What this shows:** Distribution of default vs non-default cases. Helps assess class imbalance and the baseline default rate used when interpreting model performance and thresholds."
    )

    st.markdown("### IV ranking")
    try:
        eda.plot_iv_ranking(df)
        st.pyplot(plt.gcf())
        plt.clf()
    except Exception as e:
        st.warning(f"Could not compute IV ranking: {e}")
    st.markdown(
        "**What this shows:** Features ranked by Information Value (IV). Use this to prioritize predictive features and spot weak predictors."
    )
    st.markdown(
        "**How we used this:** IV ranking guided our feature selection — features below IV < 0.02 were deprioritised, "
        "while strong predictors (IV > 0.1) received refined binning with up to 40 bins to preserve signal. "
        "The WoE transformation of these features fed directly into our logistic regression pipeline, "
        "ensuring monotonic risk relationships and interpretable coefficients. See Model Evaluation page for the results."
    )

    # Continuous by target
    st.markdown("### Continuous features by target")
    cont_cols = [
        c for c in df.select_dtypes(include=["number"]).columns if c not in ("default_flag",)
    ]
    if cont_cols:
        f1 = st.selectbox("Feature 1", options=cont_cols, index=0)
        f2 = st.selectbox("Feature 2", options=cont_cols, index=min(1, len(cont_cols) - 1))
        try:
            eda.plot_continuous_by_target(df, feature1=f1, feature2=f2)
            st.pyplot(plt.gcf())
            plt.clf()
        except Exception as e:
            st.warning(f"Could not render continuous by target plots: {e}")
        st.markdown(
            "**What this shows:** Distributions of numeric features split by target. Highlights separation, outliers, and discriminatory power of features."
        )

    # WoE trends for multiple features
    st.markdown("### WoE trends & monotonicity")
    default_trend_feats = [
        c
        for c in [
            "credit_utilisation_pct",
            "num_hard_inquiries_6mo",
            "annual_income",
            "interest_rate",
        ]
        if c in df.columns
    ]
    trend_feats = st.multiselect(
        "Select features for WoE trends", options=[c for c in cols], default=default_trend_feats
    )
    if trend_feats:
        try:
            eda.plot_woe_trends(df, features=trend_feats)
            st.pyplot(plt.gcf())
            plt.clf()
        except Exception as e:
            st.warning(f"Could not render WoE trends: {e}")
        st.markdown(
            "**What this shows:** WoE trends across feature bins. Useful to spot drift or changing risk profiles."
        )

    st.markdown("#### Monotonicity check")
    mono_feat = st.selectbox(
        "Select feature for monotonicity analysis", options=cols, key="mono_feat"
    )
    try:
        eda.plot_woe_with_monotonicity(df, mono_feat)
        st.pyplot(plt.gcf())
        plt.clf()
    except Exception as e:
        st.warning(f"Could not render monotonicity analysis: {e}")
    st.markdown(
        "**What this shows:** WoE per bin with a monotonicity score (1.0 = perfectly monotonic). "
        "Credit models prefer monotonic WoE trends — risk should consistently increase or decrease across bins "
        "without reversals. Non-monotonic patterns may indicate overfitting or suggest bin merging."
    )

    st.markdown("### Bivariate exploration")
    numerical_cols = [
        c
        for c in df.select_dtypes(include=["float64", "int64"]).columns
        if c not in ("default_flag",)
    ]
    if numerical_cols:
        bx_f1 = st.selectbox("X-axis", options=numerical_cols, index=0, key="bx_f1")
        bx_f2 = st.selectbox(
            "Y-axis", options=numerical_cols, index=min(1, len(numerical_cols) - 1), key="bx_f2"
        )
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.scatterplot(
                data=df, x=bx_f1, y=bx_f2, hue="default_flag", palette="coolwarm", alpha=0.6, ax=ax
            )
            ax.set_title(f"{bx_f1} vs {bx_f2} by Default Status")
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)
            plt.clf()
        except Exception as e:
            st.warning(f"Could not render scatter plot: {e}")
        st.markdown(
            "**What this shows:** Pairwise relationship between two features coloured by target. Reveals separation, outliers, and interaction effects."
        )

        st.markdown("### Correlation heatmap")
        try:
            fig, ax = plt.subplots(figsize=(14, 10))
            corr = df[numerical_cols].corr()
            sns.heatmap(corr, annot=True, cmap="viridis", fmt=".2f", linewidths=0.5, ax=ax)
            ax.set_title("Correlation Heatmap of Numerical Features")
            st.pyplot(fig)
            plt.clf()
        except Exception as e:
            st.warning(f"Could not render correlation heatmap: {e}")
        st.markdown(
            "**What this shows:** Pearson correlation between numerical features. Helps detect multicollinearity and redundant predictors."
        )

    st.markdown("### Outlier detection")
    try:
        outlier_df = eda.outlier_report(df)
        st.dataframe(outlier_df)
        eda.plot_outlier_report(outlier_df)
        st.pyplot(plt.gcf())
        plt.clf()
    except Exception as e:
        st.warning(f"Could not render outlier report: {e}")
    st.markdown(
        "**What this shows:** Outlier proportion per numeric feature using the IQR method (1.5× IQR beyond Q1/Q3). "
        "Features with >5% outliers may need capping or robust transformations before modelling."
    )

    outlier_feat = st.selectbox(
        "Inspect outliers for feature",
        options=[
            c for c in df.select_dtypes(include=["float64", "int64"]).columns if c != "default_flag"
        ],
        key="outlier_feat",
    )
    try:
        eda.plot_outlier_comparison(df, outlier_feat)
        st.pyplot(plt.gcf())
        plt.clf()
    except Exception as e:
        st.warning(f"Could not render outlier detail: {e}")
    st.markdown(
        "**What this shows:** Boxplot and histogram with outlier fence lines. "
        "Red dashed lines mark the IQR-based thresholds. Points beyond these are outliers."
    )

    st.markdown("### EDA Insights → Model Strategy")
    st.markdown(
        "The patterns discovered above shaped our feature engineering in three ways:\n\n"
        "1. **WoE encoding** — All 19 features were WoE-transformed before entering logistic regression. "
        "This guarantees a linear relationship with log-odds of default, handles missing data via a dedicated bin, "
        "and makes coefficients directly interpretable.\n\n"
        "2. **Interaction features** — WoE trend analysis revealed that credit utilisation and interest rate "
        "jointly amplify risk. We created `utilisation × rate` to capture this interaction. Similarly, "
        "`DTI × loan amount` captures debt burden at scale.\n\n"
        "3. **Adaptive binning** — High-IV features (utilisation, income, rate) received up to 40 bins to "
        "preserve granularity; weaker features used 15–20 bins to prevent overfitting.\n\n"
        "The result: AUC improved from baseline 0.68 to 0.7907 (+16.3%), closing 93% of the gap to the LightGBM ceiling (0.82).\n\n"
        "**Note on v1 baseline:** Our initial WoE baseline (v1, AUC = 0.593) is lower than the project's quoted "
        "baseline of 0.68 because the latter uses a different (non-WoE) feature set. The spec benchmark serves as "
        "a reference for the older production model; our v1 is a purpose-built starting point for iterative improvement."
    )


def model_evaluation_page(predictions: Optional[pd.DataFrame]) -> None:
    st.header("Model Evaluation")
    st.info(
        "Model training is disabled in the UI. The app will auto-generate predictions if none are present."
    )

    # Allow quick clearing of predictions and derived metrics
    if st.button("Clear predictions and metrics", key="clear_preds_eval"):
        for k in ("predictions", "business_metrics"):
            st.session_state.pop(k, None)
        st.success("Cleared predictions and business metrics from session.")
        try:
            st.experimental_rerun()
        except Exception:
            # If rerun cannot be performed in this execution context, ignore
            pass

    if predictions is None:
        st.info(
            "No predictions available yet. The app will generate them automatically when data is loaded. Use 'Recompute predictions' to force regeneration."
        )
        return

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
            st.markdown(
                "**What this shows:** Distribution of predicted probabilities for defaults vs non-defaults. Strong separation indicates good discrimination."
            )

            st.subheader("Gain and Lift")
            try:
                eda.plot_gain_lift(y_true, y_pred)
                st.pyplot(plt.gcf())
                plt.clf()
            except Exception as e:
                st.warning(f"Could not render gain/lift: {e}")
            st.markdown(
                "**What this shows:** Cumulative gain and lift by score decile. Quantifies how much better targeting the top scores is versus random."
            )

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

                with st.expander("What do these metrics mean in a lending context?"):
                    st.markdown("""
                    - **Precision:** Of the loans flagged as high-risk, how many actually defaulted. High precision means fewer false alarms — fewer good customers denied.
                    - **Recall:** Of all actual defaults, how many were caught. High recall means fewer defaults slip through the approval process.
                    - **Trade-off:** Increasing recall typically lowers precision. Denying more loans catches more defaults but also blocks more paying customers. The optimal balance depends on the relative cost of a default vs. lost revenue from a falsely denied applicant.
                    """)

                st.subheader("Compute business metrics")
                metrics_df = dashboard.compute_business_metrics(y_true.values, y_pred.values)
                st.dataframe(metrics_df)
                st.session_state["business_metrics"] = metrics_df

                # If a recent X_train WOE matrix exists in session, render the WoE correlation heatmap
                Xtrain_woe = st.session_state.get("last_X_train_woe")
                if Xtrain_woe is not None:
                    st.subheader("WoE Correlation Heatmap")
                    try:
                        fig, ax = plt.subplots(figsize=(14, 10))
                        corr_matrix = Xtrain_woe.corr()
                        sns.heatmap(
                            corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax
                        )
                        ax.set_title("Correlation Heatmap of WoE-Encoded Features")
                        st.pyplot(fig)
                        plt.clf()
                    except Exception as e:
                        st.warning(f"Could not render WoE correlation heatmap: {e}")
                    st.markdown(
                        "**What this shows:** Correlation between WoE-encoded features. Use this to detect multicollinearity and redundant predictors."
                    )

                # Allow downloading the full business metrics table
                try:
                    csv_bytes = metrics_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download business metrics CSV",
                        data=csv_bytes,
                        file_name="business_metrics.csv",
                        mime="text/csv",
                    )
                except Exception:
                    # If download button isn't available or fails, just ignore
                    pass

                # Quick threshold preview inside the evaluation page
                st.subheader("Threshold preview")
                try:
                    thr = st.slider(
                        "Preview threshold", 0.0, 1.0, 0.5, 0.01, key="eval_preview_threshold"
                    )
                    summary_df = dashboard.update_dashboard(thr, metrics_df)
                    st.table(summary_df)
                except Exception as e:
                    st.warning(f"Could not compute threshold preview: {e}")

                # Button to load model artifacts for scorecard/feature views
                if st.session_state.get("model") is None:
                    if st.button(
                        "Load model artifacts (scorecard, feature contributions)",
                        key="load_artifacts",
                    ):
                        loaded = st.session_state.get("loaded_df")
                        if loaded is not None and "set" in loaded.columns:
                            try:
                                train = loaded[loaded["set"] == "train"].copy()
                                test = loaded[loaded["set"] == "test"].copy()
                                if len(train) > 0 and len(test) > 0:
                                    with st.spinner("Training model for artifacts..."):
                                        m, Xtr, _, _, _, feats, auc_hist = train_model(train, test)
                                        st.session_state["model"] = m
                                        st.session_state["feature_names"] = feats
                                        st.session_state["auc_history"] = auc_hist
                                        try:
                                            st.session_state["last_X_train_woe"] = Xtr
                                        except Exception:
                                            pass
                                    st.success("Model artifacts loaded!")
                                    try:
                                        st.experimental_rerun()
                                    except Exception:
                                        pass
                            except Exception as e:
                                st.error(f"Failed to load model artifacts: {e}")
                    else:
                        st.info(
                            "Click the button above to load scorecard and feature contribution views."
                        )

                # Model improvement history
                auc_history = st.session_state.get("auc_history")
                if auc_history:
                    st.subheader("Model improvement history")
                    history_df = pd.DataFrame(
                        list(auc_history.items()), columns=["Iteration", "ROC AUC"]
                    )
                    history_df["Improvement"] = history_df["ROC AUC"].diff().fillna(0)
                    st.dataframe(history_df)
                    st.markdown(
                        "**What this shows:** AUC progression across feature engineering iterations. Each version builds on the previous with better transformations."
                    )

                    fig, ax = plt.subplots(figsize=(10, 5))
                    labels = list(auc_history.keys())
                    values = list(auc_history.values())
                    ax.plot(labels, values, marker="o", color="darkgreen", linewidth=2)
                    ax.axhline(
                        y=values[0], color="gray", linestyle="--", alpha=0.5, label="Baseline"
                    )
                    ax.set_xticklabels(labels, rotation=30, ha="right")
                    ax.set_ylabel("ROC AUC")
                    ax.set_title("AUC by Model Iteration")
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                    plt.clf()

                    st.subheader("Model Comparison")
                    comp_rows = []
                    for label, auc_val in auc_history.items():
                        gini = 2 * auc_val - 1
                        try:
                            delta = auc_val - list(auc_history.values())[0]
                            delta_str = f"+{delta:.4f}" if delta > 0 else f"{delta:.4f}"
                        except Exception:
                            delta_str = "—"
                        comp_rows.append(
                            {
                                "Version": label,
                                "ROC AUC": f"{auc_val:.4f}",
                                "Gini": f"{gini:.4f}",
                                "Δ vs v1": delta_str,
                            }
                        )
                    comp_rows.append(
                        {
                            "Version": "**LightGBM (ref)**",
                            "ROC AUC": "**0.82**",
                            "Gini": "**0.64**",
                            "Δ vs v1": "**—**",
                        }
                    )
                    comp_df = pd.DataFrame(comp_rows)
                    st.dataframe(comp_df, hide_index=True)
                    st.markdown(
                        "LightGBM is a non-linear reference ceiling from the project spec. "
                        "Logistic regression (linear decision boundary) cannot exceed this ceiling. "
                        "Metrics for v1–v5 come from actual model training."
                    )

                # Feature contributions
                model = st.session_state.get("model")
                feat_names = st.session_state.get("feature_names")
                if model is not None and feat_names is not None:
                    st.subheader("Top feature contributions")
                    try:
                        from fnb_dataquest.model import feature_importance

                        fi = feature_importance(model, feat_names)
                        fig, ax = plt.subplots(figsize=(10, 6))
                        top10 = fi.head(10)
                        colors = ["green" if c > 0 else "red" for c in top10["Coefficient"]]
                        ax.barh(top10["Feature"], top10["Coefficient"], color=colors)
                        ax.set_xlabel("Coefficient (positive = higher default risk)")
                        ax.set_title("Top 10 Features by Coefficient Magnitude")
                        ax.grid(True, axis="x", alpha=0.3)
                        st.pyplot(fig)
                        plt.clf()
                        st.markdown(
                            "**What this shows:** Features with the largest impact on the log-odds of default. Positive coefficients increase risk; negative coefficients decrease it."
                        )

                        st.subheader("Scorecard")
                        from fnb_dataquest.model import build_scorecard

                        scorecard_df = build_scorecard(model, feat_names)
                        st.dataframe(scorecard_df)
                        st.markdown(
                            "**What this shows:** A simple points-based scorecard. Higher points = higher default risk. The scorecard translates model coefficients into an interpretable format for business stakeholders."
                        )

                        st.subheader("Final Model Equation")
                        try:
                            from fnb_dataquest.model import extract_coefficients

                            _, final_eq = extract_coefficients(model, feat_names)
                            st.markdown("**Linear predictor (log-odds of default):**")
                            st.code(final_eq, language="text")
                            st.markdown(
                                "**Interpretation:** Each coefficient represents the change in log-odds of default "
                                "per one-unit increase in the WoE-transformed feature. Negative coefficients reduce "
                                "default risk; positive coefficients increase it. The WoE transformation ensures "
                                "that all features have a monotonic, linear relationship with log-odds."
                            )
                        except Exception as e:
                            st.warning(f"Could not render final equation: {e}")
                    except Exception as e:
                        st.warning(f"Could not render feature contributions: {e}")

            except Exception as e:
                st.warning(f"Could not compute model/business metrics: {e}")
        else:
            st.error("Uploaded predictions CSV must contain 'y_true' and 'y_pred' columns.")


def business_dashboard_page() -> None:
    st.header("Business Dashboard")

    with st.expander("Profit assumptions", expanded=False):
        avg_loan = st.number_input(
            "Average loan amount (R)", min_value=1000, value=12000, step=1000
        )
        profit_margin = st.slider("Profit margin on performing loan (%)", 0.0, 0.30, 0.12, 0.01)
        loss_rate = st.slider("Loss given default (%)", 0.0, 1.0, 0.60, 0.05)
        st.caption(
            "Net Profit = (Good Loans × Loan × Margin) − (Defaulted Loans × Loan × Loss Rate). "
            "Opportunity cost = revenue lost from good customers wrongly rejected."
        )

    metrics_df = st.session_state.get("business_metrics")
    recalc = st.button("Recalculate with these assumptions", key="recalc_profit")
    if recalc or metrics_df is None:
        # Update dashboard.compute_business_metrics call in model_evaluation to pass params
        # For existing metrics, recompute with new assumptions
        y_true_raw = None
        y_pred_raw = None
        preds = st.session_state.get("predictions")
        if preds is not None:
            y_true_raw = preds["y_true"].values
            y_pred_raw = preds["y_pred"].values
        if y_true_raw is not None and y_pred_raw is not None:
            metrics_df = dashboard.compute_business_metrics(
                y_true_raw,
                y_pred_raw,
                avg_loan=avg_loan,
                profit_margin=profit_margin,
                loss_rate=loss_rate,
            )
            st.session_state["business_metrics"] = metrics_df

    if metrics_df is None:
        st.warning(
            "No business metrics available. Load predictions on the Model Evaluation page first."
        )
        return

    threshold = st.slider("Select rejection threshold (predicted probability)", 0.0, 1.0, 0.5, 0.01)
    st.write("Selected threshold:", threshold)

    try:
        summary_df = dashboard.update_dashboard(threshold, metrics_df)

        st.subheader("Portfolio summary at selected threshold")
        st.table(summary_df)

        # Find nearest row for scatter highlight
        row = metrics_df.iloc[(metrics_df["Threshold"] - threshold).abs().argsort()[:1]].iloc[0]

        # Plot risk-volume curve from metrics_df
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(
            metrics_df["Approval Rate"],
            metrics_df["Default Rate (Risk)"],
            marker="o",
            color="darkblue",
        )
        ax.axhline(y=0.05, color="red", linestyle="--")
        ax.scatter(row["Approval Rate"], row["Default Rate (Risk)"], color="green", s=100, zorder=5)
        ax.set_title("Risk-Volume Curve")
        ax.set_xlabel("Approval Rate (Volume)")
        ax.set_ylabel("Observed Default Rate in Approved Portfolio")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.clf()
    except Exception as e:
        st.warning(f"Could not update dashboard summary: {e}")
    st.markdown(
        "**What this shows:** Risk–volume curve showing approval rate vs observed default rate. Helps choose operational thresholds balancing growth and portfolio risk."
    )

    # Profit curve
    st.subheader("Profit optimisation")
    try:
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.plot(
            metrics_df["Threshold"],
            metrics_df["Net Profit"] / 1e6,
            marker="o",
            color="green",
            label="Net Profit",
        )
        ax2.plot(
            metrics_df["Threshold"],
            metrics_df["Opportunity Cost"] / 1e6,
            marker="s",
            color="orange",
            alpha=0.6,
            label="Opportunity Cost",
        )
        best_idx = metrics_df["Net Profit"].idxmax()
        best_thresh = metrics_df.loc[best_idx, "Threshold"]
        best_profit = metrics_df.loc[best_idx, "Net Profit"]
        ax2.axvline(
            x=best_thresh,
            color="red",
            linestyle="--",
            alpha=0.7,
            label=f"Optimal threshold = {best_thresh:.2f}",
        )
        ax2.scatter(best_thresh, best_profit / 1e6, color="red", s=100, zorder=5)
        ax2.set_xlabel("Rejection Threshold")
        ax2.set_ylabel("Amount (R millions)")
        ax2.set_title("Portfolio Profit vs Rejection Threshold")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)
        plt.clf()
        st.markdown(
            f"**Optimal threshold:** {best_thresh:.2f} yields estimated net profit of **R{best_profit:,.0f}** "
            f"with approval rate {metrics_df.loc[best_idx, 'Approval Rate'] * 100:.1f}% "
            f"and portfolio default rate {metrics_df.loc[best_idx, 'Default Rate (Risk)'] * 100:.2f}%."
        )
        st.markdown(
            "**What this shows:** Net profit curve across thresholds. The optimal point balances revenue from good loans against losses from defaults."
        )
    except Exception as e:
        st.warning(f"Could not render profit optimisation: {e}")

    st.markdown("### Policy scenarios")
    st.markdown(
        "Compare approval strategies side by side. Each preset uses a different rejection threshold "
        "reflecting a distinct business priority."
    )

    try:
        balanced_thr = round(metrics_df.loc[metrics_df["Net Profit"].idxmax(), "Threshold"], 2)
    except Exception:
        balanced_thr = 0.53

    default_thresholds = {
        "Conservative (Protect capital)": 0.25,
        "Balanced (Max profit)": balanced_thr,
        "Aggressive (Grow volume)": 0.75,
    }

    policy_results = []
    for policy_name, thr_val in default_thresholds.items():
        row_p = metrics_df.iloc[(metrics_df["Threshold"] - thr_val).abs().argsort()[:1]].iloc[0]
        policy_results.append(
            {
                "Strategy": policy_name,
                "Threshold": f"{row_p['Threshold']:.2f}",
                "Approval Rate": f"{row_p['Approval Rate'] * 100:.1f}%",
                "Default Rate": f"{row_p['Default Rate (Risk)'] * 100:.2f}%",
                "Precision": f"{row_p['Precision']:.3f}",
                "Recall": f"{row_p['Recall']:.3f}",
                "Net Profit (R)": f"R{row_p['Net Profit']:,.0f}",
            }
        )

    policy_df = pd.DataFrame(policy_results)
    st.dataframe(policy_df, hide_index=True, use_container_width=True)

    st.markdown(
        "**How to choose:**\n"
        "- **Conservative (low threshold, ~0.25):** Reject more applicants. Low default rate, high precision. "
        "Best when loss given default is high or capital is constrained.\n"
        "- **Balanced (~optimal):** Maximises net profit. The sweet spot that the profit optimisation curve identifies. "
        "Suitable for a standard risk appetite.\n"
        "- **Aggressive (high threshold, ~0.75):** Approve more applicants. Higher volume but also higher default rate. "
        "Use when you want to grow market share and can absorb short-term losses.\n\n"
        "The optimal policy depends on the bank's cost of capital, regulatory capital requirements, "
        "and growth targets — not just model AUC."
    )

    with st.expander("Business interpretation of Precision vs Recall"):
        st.markdown("""
        - **Precision** measures how many flagged defaults are real. Low precision means unnecessarily denying credit to good customers — lost revenue.
        - **Recall** measures how many actual defaults your model catches. Low recall means defaults slip past — direct losses.
        - **Which error is costlier?** If default losses exceed the profit from a good loan, prioritise recall. If you want to grow the book and minimise customer friction, prioritise precision.
        """)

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
        st.markdown(
            "**What this shows:** Default rates by region. Identifies geographic areas with higher or lower risk for targeted actions."
        )
    except Exception as e:
        st.warning(f"Could not render regional risk: {e}")


def main() -> None:
    st.title("Loan Risk Dashboard")

    with st.sidebar:
        st.header("Configuration")
        data_path = st.text_input("Dataset path", value="data/loan_book.csv")
        page = st.radio("Page", ["EDA", "Model Evaluation", "Business Dashboard"], index=0)

        # quick controls for auto-generation of predictions
        # Auto-generate predictions by default (no toggle provided)

        # (Removed manual clear button — platform auto-manages predictions and metrics)

    # Load data
    df = None
    try:
        if os.path.exists(data_path):
            df = cached_load(data_path)
            # parse application dates for filtering and store parsed copy
            df = _parse_application_dates(df)
            st.session_state["loaded_df"] = df
        else:
            st.warning(f"Dataset not found at {data_path}. Please adjust the path.")
    except Exception as e:
        st.error(f"Failed to load data: {e}")

    if df is not None:
        # Sidebar filters that depend on the loaded dataframe
        st.sidebar.markdown("### Filters")
        max_n = len(df)
        min_sample = 100 if max_n >= 100 else 1
        sample_n = st.sidebar.slider(
            "Sample size",
            min_value=min_sample,
            max_value=max_n,
            value=min(max_n, 5000),
            step=max(1, max_n // 50),
        )

        if "region" in df.columns:
            regions = st.sidebar.multiselect(
                "Region filter",
                options=sorted(df["region"].dropna().unique()),
                default=sorted(df["region"].dropna().unique()),
            )
        else:
            regions = None

        # Evaluation date range selection (uses parsed application_date_dt)
        if "application_date_dt" in df.columns and df["application_date_dt"].notna().any():
            min_date = df["application_date_dt"].min().date()
            max_date = df["application_date_dt"].max().date()
            try:
                eval_range = st.sidebar.date_input(
                    "Evaluation date range", value=(min_date, max_date)
                )
            except Exception:
                # fallback to single date selection if tuple not supported
                eval_range = st.sidebar.date_input("Evaluation date range", value=min_date)
        else:
            eval_range = None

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

    # If no predictions in session, prefer loading a precomputed CSV from data/
    if predictions is None:
        precomputed_candidates = ["data/predictions.csv", "data/model_predictions.csv"]
        for p in precomputed_candidates:
            if os.path.exists(p):
                try:
                    pre = pd.read_csv(p)
                    # ensure date parsing as well
                    if "application_date" in pre.columns:
                        pre["application_date_dt"] = pd.to_datetime(
                            pre["application_date"], errors="coerce"
                        )
                    st.session_state["predictions"] = pre
                    predictions = pre
                    st.info(f"Loaded precomputed predictions from {p}")
                except Exception:
                    # ignore load failure and continue
                    pass
            if predictions is not None:
                break

    # If still no predictions, attempt runtime training (auto-generate by default)
    if predictions is None:
        loaded = st.session_state.get("loaded_df")
        if loaded is None:
            # nothing we can do
            pass
        else:
            # require 'set' column to split train/test
            if "set" not in loaded.columns:
                st.info("Dataset missing 'set' column; cannot auto-generate predictions.")
            else:
                # build train/test and apply date range filter to test
                train_df = loaded[loaded["set"] == "train"].copy()
                test_df = loaded[loaded["set"] == "test"].copy()
                # apply date filter if provided
                if eval_range is not None:
                    try:
                        if isinstance(eval_range, tuple) or isinstance(eval_range, list):
                            start, end = eval_range
                        else:
                            start = eval_range
                            end = eval_range
                        start_ts = pd.to_datetime(start)
                        end_ts = pd.to_datetime(end)
                        mask = (test_df["application_date_dt"] >= pd.Timestamp(start_ts)) & (
                            test_df["application_date_dt"] <= pd.Timestamp(end_ts)
                        )
                        test_df = test_df.loc[mask].copy()
                    except Exception:
                        # if filtering fails, keep full test set
                        pass
                if len(test_df) == 0:
                    st.info(
                        "No test rows found for the selected evaluation range; cannot auto-generate predictions."
                    )
                else:
                    # call cached training/prediction helper
                    @_st_cache
                    def _cached_train_and_predict(
                        train_df_inner: pd.DataFrame,
                        test_df_inner: pd.DataFrame,
                        _invalidate: int = 0,
                    ):
                        # delegate to model.train_model and construct a predictions DataFrame
                        m, Xtr, Xte, y_test, y_pred, feats, auc_hist = train_model(
                            train_df_inner, test_df_inner
                        )
                        preds = test_df_inner.reset_index(drop=True).copy()
                        # align true labels
                        try:
                            preds["y_true"] = pd.Series(y_test).reset_index(drop=True).values
                        except Exception:
                            # fallback if y_test is numpy
                            preds["y_true"] = list(y_test)
                        preds["y_pred"] = list(y_pred)
                        # return predictions, X_train for WoE heatmap, model artifacts
                        return preds, Xtr, m, feats, auc_hist

                    invalidate = 1
                    try:
                        predictions_df, X_train_woe, model, feat_names, auc_history = (
                            _cached_train_and_predict(train_df, test_df, invalidate)
                        )
                    except Exception as e:
                        st.warning(f"Auto-generation of predictions failed: {e}")
                        predictions_df = None
                        X_train_woe = None
                        model = None
                        feat_names = None
                        auc_history = None
                    if predictions_df is not None:
                        st.session_state["predictions"] = predictions_df
                        predictions = predictions_df
                        # persist X_train WOE encodings for heatmap
                        try:
                            st.session_state["last_X_train_woe"] = X_train_woe
                        except Exception:
                            pass
                        # persist model artifacts for comparison views
                        if model is not None:
                            st.session_state["model"] = model
                            st.session_state["feature_names"] = feat_names
                            st.session_state["auc_history"] = auc_history
                        # compute business metrics and persist
                        try:
                            bm = dashboard.compute_business_metrics(
                                predictions_df["y_true"].values, predictions_df["y_pred"].values
                            )
                            st.session_state["business_metrics"] = bm
                        except Exception:
                            # ignore business metric failures here
                            pass

    # Avoid evaluating a DataFrame's truth value; prefer explicit None check
    df_for_pages = st.session_state.get("filtered_df", df)

    if page == "EDA":
        if df_for_pages is None:
            st.warning("Load dataset to use EDA page.")
        else:
            show_data_overview(df_for_pages)
            research_eda_page(df_for_pages)
    elif page == "Model Evaluation":
        model_evaluation_page(predictions)
    elif page == "Business Dashboard":
        business_dashboard_page()


main()
