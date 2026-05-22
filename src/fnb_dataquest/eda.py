import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def calculate_woe_iv(data, feature, target):
    df_temp = data[[feature, target]].copy()
    if df_temp[feature].dtype in ["float64", "int64"]:
        df_temp[feature] = pd.qcut(df_temp[feature], q=10, duplicates="drop").astype(str)

    df_temp[feature] = df_temp[feature].fillna("Missing")

    stats = df_temp.groupby(feature)[target].agg(["count", "sum"])
    stats.columns = ["Total", "Events"]
    stats["Non-Events"] = stats["Total"] - stats["Events"]

    eps = 1e-9
    total_events = stats["Events"].sum()
    total_non_events = stats["Non-Events"].sum()

    stats["Prop_Events"] = stats["Events"] / total_events
    stats["Prop_Non-Events"] = stats["Non-Events"] / total_non_events

    stats["WoE"] = np.log((stats["Prop_Non-Events"] + eps) / (stats["Prop_Events"] + eps))
    stats["IV"] = (stats["Prop_Non-Events"] - stats["Prop_Events"]) * stats["WoE"]

    iv_total = stats["IV"].sum()
    return stats, iv_total


def plot_eda_dashboard(df, column):
    stats, iv_score = calculate_woe_iv(df, column, "default_flag")

    fig, ax1 = plt.subplots(figsize=(12, 6))

    sns.barplot(x=stats.index, y=stats["Total"], color="skyblue", ax=ax1, alpha=0.6)
    ax1.set_ylabel("Count", color="blue")
    ax1.tick_params(axis="x", rotation=45)

    ax2 = ax1.twinx()
    sns.lineplot(x=stats.index, y=stats["WoE"], marker="o", color="red", ax=ax2)
    ax2.set_ylabel("Weight of Evidence (WoE)", color="red")

    plt.title(f"Interactive Analysis for {column}\nTotal IV: {iv_score:.4f}")
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()


def plot_target_distribution(df, target="default_flag"):
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(x=target, data=df, palette="viridis", hue=target, legend=False)
    plt.title("Distribution of Default Flag (Target)")
    plt.xlabel(f"{target} (0: No, 1: Yes)")
    plt.ylabel("Count")

    total = len(df)
    for p in ax.patches:
        percentage = f"{100 * p.get_height() / total:.1f}%"
        x = p.get_x() + p.get_width() / 2 - 0.05
        y = p.get_height()
        ax.annotate(percentage, (x, y), size=12, va="bottom")


def plot_continuous_by_target(
    df, feature1="credit_utilisation_pct", feature2="annual_income", target="default_flag"
):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.boxplot(x=target, y=feature1, data=df, ax=axes[0], palette="Set2", hue=target, legend=False)

    sns.boxplot(x=target, y=feature2, data=df, ax=axes[1], palette="Set2", hue=target, legend=False)
    axes[1].set_yscale("log")
    axes[1].set_title(f"{feature2} (Log Scale) by Default Status")

    plt.tight_layout()


def plot_iv_ranking(df, exclude_cols=None, target="default_flag"):
    if exclude_cols is None:
        exclude_cols = ["applicant_id_hash", target, "set", "application_date"]
    selectable_cols = [c for c in df.columns if c not in exclude_cols]

    iv_list = []
    for col in selectable_cols:
        _, iv_score = calculate_woe_iv(df, col, target)
        iv_list.append({"Feature": col, "IV": iv_score})

    iv_df = pd.DataFrame(iv_list).sort_values(by="IV", ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(x="IV", y="Feature", data=iv_df, palette="magma", hue="Feature", legend=False)
    plt.title("Feature Predictive Power (Information Value)")
    plt.axvline(x=0.02, color="gray", linestyle="--", label="Weak threshold")
    plt.axvline(x=0.1, color="blue", linestyle="--", label="Medium threshold")
    plt.axvline(x=0.3, color="red", linestyle="--", label="Strong threshold")
    plt.legend()


def plot_woe_correlation_heatmap(X_woe):
    plt.figure(figsize=(14, 10))
    corr_matrix = X_woe.corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap of WoE-Encoded Features")


def plot_woe_trends(df, features=None, target="default_flag"):
    if features is None:
        features = [
            "credit_utilisation_pct",
            "num_hard_inquiries_6mo",
            "annual_income",
            "interest_rate",
        ]

    n = len(features)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, 6 * rows))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        stats, _ = calculate_woe_iv(df, feat, target)
        sns.lineplot(x=stats.index, y=stats["WoE"], marker="o", ax=axes[i], color="teal")
        axes[i].set_title(f"WoE Trend: {feat}")
        axes[i].tick_params(axis="x", rotation=45)
        axes[i].set_ylabel("WoE")
        axes[i].grid(True, linestyle="--", alpha=0.6)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()


def plot_predicted_probability_distribution(y_true, y_pred):
    plt.figure(figsize=(10, 6))
    sns.kdeplot(y_pred[y_true == 0], label="Actual Non-Default (0)", fill=True, color="blue")
    sns.kdeplot(y_pred[y_true == 1], label="Actual Default (1)", fill=True, color="red")
    plt.title("Separation of Predicted Probabilities by Class")
    plt.xlabel("Predicted Probability of Default")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)


def plot_gain_lift(y_true, y_pred):
    results = pd.DataFrame({"actual": y_true, "prob": y_pred})
    results = results.sort_values(by="prob", ascending=False)
    results["cumulative_bad"] = results["actual"].cumsum()
    results["cumulative_total"] = np.arange(1, len(results) + 1)
    results["gain"] = results["cumulative_bad"] / results["actual"].sum()
    results["random_gain"] = results["cumulative_total"] / len(results)
    results["lift"] = results["gain"] / (results["random_gain"] + 1e-9)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.plot(
        results["random_gain"].values,
        results["gain"].values,
        label="Model",
        color="darkorange",
        lw=2,
    )
    ax1.plot([0, 1], [0, 1], "k--", label="Random")
    ax1.set_title("Cumulative Gains Chart")
    ax1.set_xlabel("% of Population (Sorted by Risk)")
    ax1.set_ylabel("% of Total Defaults Captured")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        results["random_gain"].values,
        results["lift"].values,
        label="Model Lift",
        color="royalblue",
        lw=2,
    )
    ax2.axhline(y=1, color="k", linestyle="--")
    ax2.set_title("Lift Chart")
    ax2.set_xlabel("% of Population (Sorted by Risk)")
    ax2.set_ylabel("Lift Multiplier")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()


def outlier_report(df):
    num_cols = df.select_dtypes(include=["float64", "int64"]).columns
    outlier_data = []
    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        outlier_data.append(
            {
                "Feature": col,
                "Lower Bound": round(lower, 2),
                "Upper Bound": round(upper, 2),
                "Outlier Count": len(outliers),
                "Outlier %": round(100 * len(outliers) / len(df), 2),
                "Min": round(df[col].min(), 2),
                "Max": round(df[col].max(), 2),
            }
        )
    return pd.DataFrame(outlier_data).sort_values("Outlier %", ascending=False)


def plot_outlier_report(outlier_df):
    fig, ax = plt.subplots(figsize=(12, 6))
    top = outlier_df.head(15)
    colors = ["coral" if v > 5 else "skyblue" for v in top["Outlier %"]]
    ax.barh(top["Feature"], top["Outlier %"], color=colors)
    ax.set_xlabel("Outlier Percentage (%)")
    ax.set_title("Outlier Proportion by Feature (IQR method)")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()


def plot_outlier_comparison(df, feature, target="default_flag"):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    sns.boxplot(x=target, y=feature, data=df, ax=axes[0], palette="Set2", hue=target, legend=False)
    axes[0].axhline(
        y=lower, color="red", linestyle="--", alpha=0.5, label=f"Lower fence ({lower:.1f})"
    )
    axes[0].axhline(
        y=upper, color="red", linestyle="--", alpha=0.5, label=f"Upper fence ({upper:.1f})"
    )
    axes[0].set_title(f"{feature} Outliers by Default Status")
    axes[0].legend()

    sns.histplot(df[feature], kde=True, bins=50, ax=axes[1], color="steelblue")
    axes[1].axvline(
        x=lower, color="red", linestyle="--", alpha=0.5, label=f"Lower fence ({lower:.1f})"
    )
    axes[1].axvline(
        x=upper, color="red", linestyle="--", alpha=0.5, label=f"Upper fence ({upper:.1f})"
    )
    axes[1].set_title(f"{feature} Distribution with Outlier Fences")
    axes[1].legend()

    plt.tight_layout()


def monotonicity_score(woe_series):
    vals = woe_series.values
    n = len(vals)
    if n < 2:
        return 0.0
    increases = sum(1 for i in range(1, n) if vals[i] > vals[i - 1])
    decreases = sum(1 for i in range(1, n) if vals[i] < vals[i - 1])
    total_directional = increases + decreases
    if total_directional == 0:
        return 1.0
    return abs(increases - decreases) / total_directional


def plot_woe_with_monotonicity(df, feature, target="default_flag"):
    stats, iv_score = calculate_woe_iv(df, feature, target)
    mono = monotonicity_score(stats["WoE"])

    fig, ax1 = plt.subplots(figsize=(12, 6))
    sns.barplot(x=stats.index, y=stats["Total"], color="skyblue", ax=ax1, alpha=0.6)
    ax1.set_ylabel("Count", color="blue")
    ax1.tick_params(axis="x", rotation=45)

    ax2 = ax1.twinx()
    sns.lineplot(x=stats.index, y=stats["WoE"], marker="o", color="red", ax=ax2)
    ax2.set_ylabel("Weight of Evidence (WoE)", color="red")

    mono_label = f"Monotonicity: {mono:.2f} ({'Strong' if mono > 0.8 else 'Moderate' if mono > 0.5 else 'Weak'})"
    plt.title(f"WoE Trend: {feature}  |  IV: {iv_score:.4f}  |  {mono_label}")
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()


def plot_regional_risk(df, region_col="region", target="default_flag"):
    plt.figure(figsize=(14, 7))
    region_stats = df.groupby(region_col)[target].mean().sort_values(ascending=False).reset_index()

    sns.barplot(
        x=target, y=region_col, data=region_stats, hue=region_col, palette="coolwarm", legend=False
    )
    plt.title("Default Rate by Region")
    plt.xlabel("Mean Default Rate")
    plt.ylabel("Region")
    plt.axvline(
        x=df[target].mean(), color="red", linestyle="--", label="Global Average Default Rate"
    )
    plt.legend()
    plt.grid(axis="x", linestyle="--", alpha=0.5)
