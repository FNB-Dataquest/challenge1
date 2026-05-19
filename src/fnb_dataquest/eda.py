import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def calculate_woe_iv(data, feature, target):
    df_temp = data[[feature, target]].copy()
    if df_temp[feature].dtype in ['float64', 'int64']:
        df_temp[feature] = pd.qcut(df_temp[feature], q=10, duplicates='drop').astype(str)

    df_temp[feature] = df_temp[feature].fillna('Missing')

    stats = df_temp.groupby(feature)[target].agg(['count', 'sum'])
    stats.columns = ['Total', 'Events']
    stats['Non-Events'] = stats['Total'] - stats['Events']

    eps = 1e-9
    total_events = stats['Events'].sum()
    total_non_events = stats['Non-Events'].sum()

    stats['Prop_Events'] = stats['Events'] / total_events
    stats['Prop_Non-Events'] = stats['Non-Events'] / total_non_events

    stats['WoE'] = np.log((stats['Prop_Non-Events'] + eps) / (stats['Prop_Events'] + eps))
    stats['IV'] = (stats['Prop_Non-Events'] - stats['Prop_Events']) * stats['WoE']

    iv_total = stats['IV'].sum()
    return stats, iv_total


def plot_eda_dashboard(df, column):
    stats, iv_score = calculate_woe_iv(df, column, 'default_flag')

    fig, ax1 = plt.subplots(figsize=(12, 6))

    sns.barplot(x=stats.index, y=stats['Total'], color='skyblue', ax=ax1, alpha=0.6)
    ax1.set_ylabel('Count', color='blue')
    ax1.tick_params(axis='x', rotation=45)

    ax2 = ax1.twinx()
    sns.lineplot(x=stats.index, y=stats['WoE'], marker='o', color='red', ax=ax2)
    ax2.set_ylabel('Weight of Evidence (WoE)', color='red')

    plt.title(f'Interactive Analysis for {column}\nTotal IV: {iv_score:.4f}')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
