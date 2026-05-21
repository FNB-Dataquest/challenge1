import pandas as pd
import numpy as np


INITIAL_FEATURES = [
    "age",
    "annual_income",
    "employment_length_years",
    "home_ownership",
    "region",
    "num_open_accounts",
    "loan_purpose",
    "dti_ratio",
    "credit_utilisation_pct",
]

EXTENDED_FEATURES = [
    "age",
    "annual_income",
    "employment_length_years",
    "num_open_accounts",
    "credit_utilisation_pct",
    "dti_ratio",
    "interest_rate",
    "loan_amount",
    "months_since_oldest_account",
    "num_hard_inquiries_6mo",
    "months_at_current_address",
]

ALL_MODEL_FEATURES = [
    "age",
    "annual_income",
    "employment_length_years",
    "num_open_accounts",
    "credit_utilisation_pct",
    "dti_ratio",
    "interest_rate",
    "loan_amount",
    "months_since_oldest_account",
    "num_hard_inquiries_6mo",
    "months_at_current_address",
    "home_ownership",
    "loan_purpose",
    "region",
    "total_revolving_balance",
    "pct_accounts_current",
    "num_delinquencies_2yr",
]


def get_woe_map(data, feature, target):
    df_temp = data[[feature, target]].copy()
    if df_temp[feature].dtype in ["float64", "int64"]:
        df_temp[feature] = pd.qcut(df_temp[feature], q=10, duplicates="drop").astype(str)
    df_temp[feature] = df_temp[feature].fillna("Missing")

    stats = df_temp.groupby(feature)[target].agg(["count", "sum"])
    stats.columns = ["Total", "Events"]
    stats["Non-Events"] = stats["Total"] - stats["Events"]

    eps = 1e-9
    t_e = stats["Events"].sum()
    t_ne = stats["Non-Events"].sum()

    woe_map = np.log(((stats["Non-Events"] / t_ne) + eps) / ((stats["Events"] / t_e) + eps))
    return woe_map.to_dict()


def apply_woe(val, mapping, is_numeric):
    return mapping.get(str(val), 0)


def get_optimal_woe(train, test, feat, target, bins=10):
    if train[feat].dtype in ["float64", "int64"]:
        train_feat, bin_edges = pd.qcut(train[feat], q=bins, duplicates="drop", retbins=True)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        train_bins = pd.cut(train[feat], bins=bin_edges).astype(str)
        test_bins = pd.cut(test[feat], bins=bin_edges).astype(str)
    else:
        train_bins = train[feat].fillna("Missing").astype(str)
        test_bins = test[feat].fillna("Missing").astype(str)

    temp = pd.DataFrame({"bin": train_bins, "target": train[target]})
    stats = temp.groupby("bin")["target"].agg(["count", "sum"])
    stats.columns = ["Total", "Bad"]
    stats["Good"] = stats["Total"] - stats["Bad"]

    t_b = stats["Bad"].sum()
    t_g = stats["Good"].sum()
    stats["WoE"] = np.log(((stats["Good"] / t_g) + 1e-9) / ((stats["Bad"] / t_b) + 1e-9))

    woe_map = stats["WoE"].to_dict()
    return train_bins.map(woe_map).fillna(0), test_bins.map(woe_map).fillna(0)


def get_refined_woe(train, test, feat, target, bins=15):
    if train[feat].dtype in ["float64", "int64"]:
        train_feat, bin_edges = pd.qcut(train[feat], q=bins, duplicates="drop", retbins=True)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        train_bins = pd.cut(train[feat], bins=bin_edges).astype(str)
        test_bins = pd.cut(test[feat], bins=bin_edges).astype(str)
    else:
        train_bins = train[feat].fillna("Missing").astype(str)
        test_bins = test[feat].fillna("Missing").astype(str)

    temp = pd.DataFrame({"bin": train_bins, "target": train[target]})
    stats = temp.groupby("bin")["target"].agg(["count", "sum"])
    stats.columns = ["Total", "Bad"]
    stats["Good"] = stats["Total"] - stats["Bad"]

    t_b = stats["Bad"].sum()
    t_g = stats["Good"].sum()
    stats["WoE"] = np.log(((stats["Good"] + 0.5) / t_g) / ((stats["Bad"] + 0.5) / t_b))

    woe_map = stats["WoE"].to_dict()
    return train_bins.map(woe_map).fillna(0), test_bins.map(woe_map).fillna(0)
