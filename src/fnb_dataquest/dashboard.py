import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_business_metrics(y_true, y_pred):
    thresholds = np.linspace(0.05, 0.95, 50)
    business_metrics = []

    for t in thresholds:
        preds = (y_pred >= t).astype(int)
        approved_mask = y_pred < t

        app_rate = approved_mask.mean()
        total_approved = approved_mask.sum()
        default_rate = y_true[approved_mask].mean() if total_approved > 0 else 0

        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds)
        f1 = f1_score(y_true, preds, zero_division=0)

        business_metrics.append({
            'Threshold': t,
            'Approval Rate': app_rate,
            'Default Rate (Risk)': default_rate,
            'Approved Volume': total_approved,
            'Precision': prec,
            'Recall': rec,
            'F1': f1
        })

    metrics_df = pd.DataFrame(business_metrics)

    plt.figure(figsize=(12, 6))
    sns.lineplot(data=metrics_df, x='Approval Rate', y='Default Rate (Risk)', marker='o', color='darkblue', label='Risk-Volume Curve')
    plt.axhline(y=0.05, color='red', linestyle='--', label='Business Risk Limit (5%)')

    opt_row = metrics_df[metrics_df['Default Rate (Risk)'] <= 0.05].iloc[-1] if any(metrics_df['Default Rate (Risk)'] <= 0.05) else metrics_df.iloc[0]
    plt.scatter(opt_row['Approval Rate'], opt_row['Default Rate (Risk)'], color='green', s=100, zorder=5, label=f'Optimal (T={opt_row["Threshold"]:.2f})')

    plt.title('Risk-Volume Trade-off Dashboard')
    plt.xlabel('Approval Rate (Volume)')
    plt.ylabel('Observed Default Rate in Approved Portfolio')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    return metrics_df


def update_dashboard(threshold, metrics_df):
    row = metrics_df.iloc[(metrics_df['Threshold'] - threshold).abs().argsort()[:1]].iloc[0]

    summary_data = {
        'Metric': ['Approved Loans', 'Approval Rate (%)', 'Portfolio Default Rate (%)', 'Precision (Default Detection)', 'Recall (Default Detection)', 'F1-Score'],
        'Value': [
            f"{int(row['Approved Volume'])}",
            f"{row['Approval Rate']*100:.2f}%",
            f"{row['Default Rate (Risk)']*100:.2f}%",
            f"{row['Precision']:.4f}",
            f"{row['Recall']:.4f}",
            f"{row['F1']:.4f}"
        ]
    }
    display(pd.DataFrame(summary_data))
