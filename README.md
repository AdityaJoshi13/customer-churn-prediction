# Customer Churn Prediction & Retention Analytics

Predicts which telecom customers are likely to cancel, explains why, and produces a ranked
list of customers for a retention team to contact.

**Data:** the public [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)
(7,043 customers, 21 columns, 26.5% churn). `src/data.py` downloads it on first run.

## Results (all measured by this code, `random_state=42`)

| | Value |
|---|---|
| Held-out test ROC-AUC, tuned XGBoost | **0.844** |
| Test recall at the chosen threshold (0.375) | **78.9%** (precision 51.4%) |
| Test recall at the default 0.5 threshold | 67.9% (precision 57.0%) |
| 5-fold CV ROC-AUC, tuned XGBoost (training set) | 0.847 |

5-fold stratified CV on the training set, before tuning (SMOTE applied inside each fold):

| Model | ROC-AUC | Recall @0.5 | Precision @0.5 |
|---|---|---|---|
| Logistic Regression | 0.845 ± 0.013 | 0.780 | 0.526 |
| Random Forest | 0.840 ± 0.008 | 0.659 | 0.596 |
| XGBoost (untuned) | 0.842 ± 0.011 | 0.605 | 0.607 |

Risk tiers on the test set (actual churn rate inside each tier):
Low 9.5%, Watch 32.0%, High 48.3%, Very high 73.4%.

**Top churn drivers (SHAP):** contract type, internet service (fiber optic), tenure,
online security, payment method (electronic check) and tech support.

**An honest note on the models:** after tuning, XGBoost and plain logistic regression end up
almost level on this dataset (test ROC-AUC 0.844 vs 0.844). The data is small and mostly
categorical, so the signal is close to linear. XGBoost is kept as the final model because it
tuned slightly better in CV and pairs naturally with SHAP's exact tree explanations; logistic
regression remains a perfectly good, simpler choice.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh            # about a minute on a laptop
open reports/dashboard.html
```

## How it works

```
data/Telco-Customer-Churn.csv
   └─ src/data.py ─ loads into SQLite, runs sql/features.sql ─> customer_features table
        └─ src/train.py
             ├─ 80/20 stratified train/test split
             ├─ pipeline: one-hot + scaling -> SMOTE -> model   (imblearn Pipeline)
             ├─ stratified 5-fold CV benchmark: LR, RF, XGBoost
             ├─ RandomizedSearchCV (40 draws) on XGBoost, scored on ROC-AUC
             ├─ threshold chosen on out-of-fold training predictions
             └─ one final evaluation on the untouched test set
        └─ src/explain.py ─ SHAP TreeExplainer, driver ranking, per-customer reasons,
                           retention list, threshold sweep
        └─ src/dashboard.py ─ reports/dashboard.html
```

### Design choices

- **SQL for feature engineering.** `sql/features.sql` builds tenure buckets, a count of add-on
  services, a count of protection services (security + tech support), lifetime average spend,
  the gap between today's bill and that average (a price-rise signal), auto-pay and
  month-to-month flags. Every feature uses only one customer's own row, so building them
  before the split leaks nothing.
- **SMOTE inside the pipeline.** Oversampling happens inside each training fold only. Doing it
  before splitting would put synthetic copies of validation customers into training and
  inflate the scores.
- **Threshold as a business decision.** A missed churner costs a customer; a wasted call costs
  a discount. The threshold is the highest one that still catches at least 78% of churners
  on out-of-fold training predictions, which gives the best precision at that recall. It is
  never tuned on the test set. `reports/threshold_sweep.csv` shows the trade-off if the
  retention team can call more or fewer people.
- **Test set touched once.** All model selection happens in cross-validation on the 80%
  training split.

## Outputs (`reports/`)

| File | What it is |
|---|---|
| `dashboard.html` | One-page retention dashboard (KPIs, tiers, drivers, ROC, confusion matrix, top customers) |
| `retention_targets.csv` | Test-set customers ranked by churn probability, with risk tier and top 3 reasons. Loads straight into Power BI or Excel |
| `metrics.json` | Every number quoted above |
| `cv_benchmark.csv`, `threshold_sweep.csv`, `risk_tiers.csv`, `feature_drivers.csv` | Supporting tables |
| `figures/` | ROC curve, confusion matrix, SHAP summary and bar charts |

## Live dashboard

`docs/index.html` is the same dashboard, published with GitHub Pages
(Settings → Pages → Deploy from a branch → `main`, folder `/docs`):
https://adityajoshi13.github.io/customer-churn-prediction/

## Limitations

- One public dataset, one snapshot in time: no time-based validation, so real-world
  performance would need checking on newer customers.
- "Top reasons" are SHAP attributions, which explain the model, not proven causes.
