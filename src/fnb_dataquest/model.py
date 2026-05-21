import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from fnb_dataquest.features import (
    INITIAL_FEATURES,
    EXTENDED_FEATURES,
    ALL_MODEL_FEATURES,
    get_woe_map,
    get_optimal_woe,
    get_refined_woe,
)


def train_model(train_df, test_df, target="default_flag"):
    train_df = train_df.copy()
    test_df = test_df.copy()
    auc_history = {}

    # v1 — baseline WoE encoding
    features_to_encode = INITIAL_FEATURES

    woe_dict = {}
    for feat in features_to_encode:
        woe_map = get_woe_map(train_df, feat, target)
        woe_dict[feat] = woe_map
        if train_df[feat].dtype in ["float64", "int64"]:
            train_df[feat + "_bin"] = (
                pd.qcut(train_df[feat], q=10, duplicates="drop").astype(str).fillna("Missing")
            )
            test_df[feat + "_bin"] = (
                pd.qcut(test_df[feat], q=10, duplicates="drop").astype(str).fillna("Missing")
            )
            train_df[feat + "_woe"] = train_df[feat + "_bin"].map(woe_map)
            test_df[feat + "_woe"] = test_df[feat + "_bin"].map(woe_map).fillna(0)
        else:
            train_df[feat + "_woe"] = train_df[feat].fillna("Missing").astype(str).map(woe_map)
            test_df[feat + "_woe"] = (
                test_df[feat].fillna("Missing").astype(str).map(woe_map).fillna(0)
            )

    print("WoE transformation complete for features.")

    woe_features = [f + "_woe" for f in features_to_encode]

    X_train = train_df[woe_features]
    y_train = train_df[target]
    X_test = test_df[woe_features]
    y_test = test_df[target]

    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train, y_train)
    y_pred_prob = log_reg.predict_proba(X_test)[:, 1]
    auc_score = roc_auc_score(y_test, y_pred_prob)
    auc_history["v1_baseline_woe"] = auc_score
    print(f"Logistic Regression Test ROC-AUC: {auc_score:.4f}")

    if auc_score >= 0.82:
        print("Target AUC of 0.82 reached!")
    else:
        print("Target AUC not reached. Consider further feature engineering or refined binning.")

    # v2 — optimal WoE on extended features
    extended_features = EXTENDED_FEATURES

    X_train_new = pd.DataFrame()
    X_test_new = pd.DataFrame()

    for f in extended_features:
        tr_woe, ts_woe = get_optimal_woe(train_df, test_df, f, target)
        X_train_new[f + "_woe"] = tr_woe
        X_test_new[f + "_woe"] = ts_woe

    model_v2 = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model_v2.fit(X_train_new, y_train)
    y_pred_v2 = model_v2.predict_proba(X_test_new)[:, 1]

    new_auc = roc_auc_score(y_test, y_pred_v2)
    auc_history["v2_extended_woe"] = new_auc
    print(f"Improved Logistic Regression ROC-AUC: {new_auc:.4f}")

    # v3 — refined WoE on all model features
    all_model_features = ALL_MODEL_FEATURES

    X_train_v3 = pd.DataFrame()
    X_test_v3 = pd.DataFrame()

    for f in all_model_features:
        tr_woe, ts_woe = get_refined_woe(train_df, test_df, f, target)
        X_train_v3[f + "_woe"] = tr_woe
        X_test_v3[f + "_woe"] = ts_woe

    model_v3 = LogisticRegression(
        class_weight="balanced", C=0.1, max_iter=2000, random_state=42, solver="liblinear"
    )
    model_v3.fit(X_train_v3, y_train)
    y_pred_v3 = model_v3.predict_proba(X_test_v3)[:, 1]

    final_auc = roc_auc_score(y_test, y_pred_v3)
    auc_history["v3_refined_woe"] = final_auc
    print(f"Refined Logistic Regression ROC-AUC: {final_auc:.4f}")

    # v4 — with interaction features
    train_df["util_x_rate"] = train_df["credit_utilisation_pct"] * train_df["interest_rate"]
    test_df["util_x_rate"] = test_df["credit_utilisation_pct"] * test_df["interest_rate"]

    train_df["dti_x_loan"] = train_df["dti_ratio"] * train_df["loan_amount"]
    test_df["dti_x_loan"] = test_df["dti_ratio"] * test_df["loan_amount"]

    interaction_features = ["util_x_rate", "dti_x_loan"]
    final_feature_list = all_model_features + interaction_features

    X_train_v4 = pd.DataFrame()
    X_test_v4 = pd.DataFrame()

    for f in final_feature_list:
        tr_woe, ts_woe = get_refined_woe(train_df, test_df, f, target, bins=20)
        X_train_v4[f + "_woe"] = tr_woe
        X_test_v4[f + "_woe"] = ts_woe

    model_v4 = LogisticRegression(
        class_weight="balanced", C=0.5, max_iter=3000, random_state=42, solver="lbfgs"
    )
    model_v4.fit(X_train_v4, y_train)
    y_pred_v4 = model_v4.predict_proba(X_test_v4)[:, 1]

    final_auc_v4 = roc_auc_score(y_test, y_pred_v4)
    auc_history["v4_interactions"] = final_auc_v4
    print(f"Final Iteration ROC-AUC: {final_auc_v4:.4f}")

    # v5 — final with L1 penalty and months_since_last_delinquency
    final_feature_list_v5 = final_feature_list + ["months_since_last_delinquency"]

    X_train_v5 = pd.DataFrame()
    X_test_v5 = pd.DataFrame()

    for f in final_feature_list_v5:
        b = (
            40
            if f in ["interest_rate", "annual_income", "credit_utilisation_pct", "util_x_rate"]
            else 20
        )
        tr_woe, ts_woe = get_refined_woe(train_df, test_df, f, target, bins=b)
        X_train_v5[f + "_woe"] = tr_woe
        X_test_v5[f + "_woe"] = ts_woe

    model_v5 = LogisticRegression(
        penalty="l1",
        class_weight="balanced",
        C=1.0,
        max_iter=5000,
        random_state=42,
        solver="liblinear",
    )
    model_v5.fit(X_train_v5, y_train)
    y_pred_v5 = model_v5.predict_proba(X_test_v5)[:, 1]

    final_auc_v5 = roc_auc_score(y_test, y_pred_v5)
    auc_history["v5_optimized"] = final_auc_v5
    print(f"Final Optimized ROC-AUC: {final_auc_v5:.4f}")

    return model_v5, X_train_v5, X_test_v5, y_test, y_pred_v5, final_feature_list_v5, auc_history


def feature_importance(model, feature_names):
    coefs = model.coef_[0]
    return pd.DataFrame(
        {
            "Feature": feature_names,
            "Coefficient": coefs,
            "Abs Coefficient": np.abs(coefs),
        }
    ).sort_values("Abs Coefficient", ascending=False)


def build_scorecard(model, feature_names, scale=100, offset=500):
    coefs = model.coef_[0]
    intercept = model.intercept_[0]
    total_coef = np.sum(np.abs(coefs))
    if total_coef == 0:
        total_coef = 1
    points = {}
    for feat, c in zip(feature_names, coefs):
        contribution = (c / total_coef) * scale
        points[feat] = round(contribution, 1)
    base_points = round((intercept / total_coef) * scale + offset)
    return pd.DataFrame(
        {
            "Feature": list(points.keys()) + ["Base"],
            "Points": list(points.values()) + [base_points],
        }
    ).sort_values("Points", ascending=False)


def extract_coefficients(model, feature_names):
    intercept = model.intercept_[0]
    coefs = model.coef_[0]

    coef_summary = pd.DataFrame(
        {"Feature": feature_names, "Coefficient": coefs, "Abs_Coefficient": np.abs(coefs)}
    ).sort_values(by="Abs_Coefficient", ascending=False)

    equation_terms = [f"({c:.4f} * {feat})" for c, feat in zip(coefs, feature_names)]
    final_equation = f"Log-Odds(Default) = {intercept:.4f} + " + " + ".join(equation_terms)

    print("--- Model Parameter Extraction ---")
    print(f"Intercept: {intercept:.4f}")
    print("\nTop 5 Coefficients by Magnitude:")
    print(coef_summary.head(5))

    print("\n--- Formulated Log-Odds Equation ---")
    print(final_equation[:500] + "...")

    return coef_summary, final_equation
