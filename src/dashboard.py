"""Build a single-file HTML retention dashboard from the report outputs.

Open reports/dashboard.html in any browser. The CSVs in reports/ are the same data in a
form you can load into Power BI or Excel (retention_targets.csv, risk_tiers.csv,
feature_drivers.csv).
"""
import base64
import json

import pandas as pd

from config import FIGURES, REPORTS


def img(name: str) -> str:
    data = base64.b64encode((FIGURES / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{name}">'


def main() -> None:
    m = json.loads((REPORTS / "metrics.json").read_text())
    t = m["test_xgboost_tuned_threshold"]
    tiers = pd.read_csv(REPORTS / "risk_tiers.csv")
    targets = pd.read_csv(REPORTS / "retention_targets.csv")
    bench = pd.read_csv(REPORTS / "cv_benchmark.csv")[
        ["model", "roc_auc_mean", "roc_auc_std", "recall_mean", "precision_mean"]]
    flagged = targets[targets.flag_for_retention == 1]
    monthly_at_risk = flagged.MonthlyCharges.sum()

    kpis = [
        ("Customers", f"{m['dataset']['rows']:,}"),
        ("Churn rate", f"{m['dataset']['churn_rate']:.1%}"),
        ("Test ROC-AUC", f"{t['roc_auc']:.3f}"),
        ("Test recall", f"{t['recall']:.1%}"),
        ("Test precision", f"{t['precision']:.1%}"),
        ("Flagged (test set)", f"{len(flagged)} of {len(targets)}"),
        ("Monthly revenue flagged", f"${monthly_at_risk:,.0f}"),
    ]
    kpi_html = "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{k}</div></div>'
                       for k, v in kpis)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Telco churn: retention dashboard</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#222;max-width:1200px}}
h1{{margin-bottom:4px}} .sub{{color:#666;margin-bottom:20px}}
.kpis{{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:24px}}
.kpi{{border:1px solid #ddd;border-radius:8px;padding:12px 16px;min-width:130px}}
.kpi .v{{font-size:22px;font-weight:600}} .kpi .l{{color:#666;font-size:13px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
img{{max-width:100%;border:1px solid #eee;border-radius:6px}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border-bottom:1px solid #eee;padding:6px 10px;text-align:left}}
</style></head><body>
<h1>Telco churn: retention dashboard</h1>
<div class="sub">Tuned XGBoost, decision threshold {t['threshold']} (catch at least 78% of churners).
All model figures are on the 20% held-out test set ({m['dataset']['test_rows']} customers).</div>
<div class="kpis">{kpi_html}</div>
<div class="grid">
<div><h3>Risk tiers vs. what actually happened</h3>{tiers.to_html(index=False)}</div>
<div><h3>Model benchmark (5-fold CV on training set)</h3>{bench.to_html(index=False)}</div>
<div><h3>What drives churn</h3>{img("shap_bar.png")}</div>
<div><h3>SHAP summary</h3>{img("shap_summary.png")}</div>
<div><h3>ROC curve</h3>{img("roc_test.png")}</div>
<div><h3>Confusion matrix</h3>{img("confusion_test.png")}</div>
</div>
<h3>Top 25 customers to contact</h3>
{targets.head(25).to_html(index=False)}
</body></html>"""
    (REPORTS / "dashboard.html").write_text(html)
    # GitHub Pages serves the docs/ folder; .nojekyll publishes the file as it is
    docs = REPORTS.parent / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "index.html").write_text(html)
    (docs / ".nojekyll").touch()
    print("Wrote", REPORTS / "dashboard.html", "and docs/index.html")


if __name__ == "__main__":
    main()
