"""Explain the tuned XGBoost model with SHAP and score customers for retention.

Outputs
- reports/figures/shap_summary.png, shap_bar.png
- reports/feature_drivers.csv   (mean |SHAP| per original column, one-hot columns summed)
- reports/retention_targets.csv (test-set customers with churn probability, risk tier and
                                 each customer's top 3 reasons; ready for Excel or Power BI)
- reports/threshold_sweep.csv   (precision/recall trade-off at several thresholds)
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_score, recall_score

from config import CATEGORICAL, FIGURES, ID_COL, MODELS, NUMERIC, REPORTS, TARGET


def original_column(encoded_name: str) -> str:
    """Map 'cat__Contract_Month-to-month' -> 'Contract', 'num__tenure' -> 'tenure'."""
    kind, rest = encoded_name.split("__", 1)
    if kind == "num":
        return rest
    for col in sorted(CATEGORICAL, key=len, reverse=True):
        if rest.startswith(col + "_"):
            return col
    return rest


def main() -> None:
    bundle = joblib.load(MODELS / "xgb_churn.joblib")
    pipe, thr = bundle["model"], bundle["threshold"]
    test = pd.read_csv(REPORTS / "test_split.csv")
    X = test[CATEGORICAL + NUMERIC]

    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xt)

    pretty = [c.split("__", 1)[1] for c in Xt.columns]
    shap.summary_plot(sv, Xt.set_axis(pretty, axis=1), show=False, max_display=15)
    plt.tight_layout(); plt.savefig(FIGURES / "shap_summary.png", dpi=150); plt.close()

    # Aggregate one-hot columns back to the original business columns
    abs_mean = pd.Series(np.abs(sv).mean(axis=0), index=Xt.columns)
    drivers = (abs_mean.groupby(abs_mean.index.map(original_column)).sum()
               .sort_values(ascending=False).rename("mean_abs_shap"))
    drivers.to_csv(REPORTS / "feature_drivers.csv")
    ax = drivers.head(12)[::-1].plot.barh(figsize=(6, 5))
    ax.set_xlabel("mean |SHAP value| (impact on churn log-odds)")
    ax.set_title("Top churn drivers (test set)")
    plt.tight_layout(); plt.savefig(FIGURES / "shap_bar.png", dpi=150); plt.close()
    print("Top drivers:\n", drivers.head(8).round(3).to_string())

    # Per-customer reasons: the 3 original columns pushing this customer most toward churn
    sv_df = pd.DataFrame(sv, columns=Xt.columns)
    per_col = sv_df.T.groupby(Xt.columns.map(original_column)).sum().T
    reasons = per_col.apply(
        lambda r: "; ".join(f"{c}={test.loc[r.name, c]}"
                            for c in r[r > 0].sort_values(ascending=False).index[:3]),
        axis=1)

    proba = pipe.predict_proba(X)[:, 1]
    targets = pd.DataFrame({
        ID_COL: test[ID_COL],
        "churn_probability": proba.round(4),
        "risk_tier": pd.cut(proba, [0, thr, 0.5, 0.75, 1.0],
                            labels=["Low", "Watch", "High", "Very high"], include_lowest=True),
        "flag_for_retention": (proba >= thr).astype(int),
        "top_reasons": reasons,
        "Contract": test["Contract"], "tenure": test["tenure"],
        "MonthlyCharges": test["MonthlyCharges"], "actually_churned": test[TARGET],
    }).sort_values("churn_probability", ascending=False)
    targets.to_csv(REPORTS / "retention_targets.csv", index=False)

    # Precision/recall trade-off, for choosing how many customers retention can contact
    y = test[TARGET].values
    rows = []
    for t in sorted({round(thr, 3), 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60}):
        pred = (proba >= t).astype(int)
        rows.append({"threshold": t, "customers_flagged": int(pred.sum()),
                     "recall": round(recall_score(y, pred), 3),
                     "precision": round(precision_score(y, pred), 3)})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(REPORTS / "threshold_sweep.csv", index=False)
    print(sweep.to_string(index=False))

    tier = targets.groupby("risk_tier", observed=True).agg(
        customers=(ID_COL, "count"), actual_churn_rate=("actually_churned", "mean"))
    print(tier.round(3))
    tier.round(4).to_csv(REPORTS / "risk_tiers.csv")


if __name__ == "__main__":
    main()
