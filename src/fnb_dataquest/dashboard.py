import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_business_metrics(y_true, y_pred, avg_loan=12000, profit_margin=0.12, loss_rate=0.60):
    thresholds = np.linspace(0.05, 0.95, 50)
    business_metrics = []

    for t in thresholds:
        preds = (y_pred >= t).astype(int)
        approved_mask = y_pred < t
        rejected_mask = y_pred >= t

        app_rate = approved_mask.mean()
        total_approved = int(approved_mask.sum())
        total_rejected = int(rejected_mask.sum())
        default_rate = y_true[approved_mask].mean() if total_approved > 0 else 0

        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds)
        f1 = f1_score(y_true, preds, zero_division=0)

        # Profit assumptions
        approved_defaults = int(y_true[approved_mask].sum()) if total_approved > 0 else 0
        approved_good = total_approved - approved_defaults
        rejected_good = int((y_true[rejected_mask] == 0).sum()) if total_rejected > 0 else 0

        expected_revenue = approved_good * avg_loan * profit_margin
        expected_loss = approved_defaults * avg_loan * loss_rate
        net_profit = expected_revenue - expected_loss
        opportunity_cost = rejected_good * avg_loan * profit_margin

        business_metrics.append(
            {
                "Threshold": t,
                "Approval Rate": app_rate,
                "Default Rate (Risk)": default_rate,
                "Approved Volume": total_approved,
                "Precision": prec,
                "Recall": rec,
                "F1": f1,
                "Approved Defaults": approved_defaults,
                "Approved Good": approved_good,
                "Rejected Good": rejected_good,
                "Expected Revenue": expected_revenue,
                "Expected Loss": expected_loss,
                "Net Profit": net_profit,
                "Opportunity Cost": opportunity_cost,
            }
        )

    metrics_df = pd.DataFrame(business_metrics)

    return metrics_df


def update_dashboard(threshold, metrics_df):
    row = metrics_df.iloc[(metrics_df["Threshold"] - threshold).abs().argsort()[:1]].iloc[0]

    net_profit = row.get("Net Profit", 0)
    opp_cost = row.get("Opportunity Cost", 0)

    summary_data = {
        "Metric": [
            "Approved Loans",
            "Approval Rate (%)",
            "Portfolio Default Rate (%)",
            "Precision (Default Detection)",
            "Recall (Default Detection)",
            "F1-Score",
            "Estimated Net Profit (R)",
            "Opportunity Cost (R)",
        ],
        "Value": [
            f"{int(row['Approved Volume'])}",
            f"{row['Approval Rate'] * 100:.2f}%",
            f"{row['Default Rate (Risk)'] * 100:.2f}%",
            f"{row['Precision']:.4f}",
            f"{row['Recall']:.4f}",
            f"{row['F1']:.4f}",
            f"{net_profit:,.0f}" if net_profit != 0 else "R0",
            f"{opp_cost:,.0f}" if opp_cost != 0 else "R0",
        ],
    }
    return pd.DataFrame(summary_data)
