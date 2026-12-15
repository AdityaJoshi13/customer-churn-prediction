"""Benchmark, tune and evaluate churn models.

Steps
1. Build features with SQL (src/data.py) and hold out 20% of customers as a test set.
2. Benchmark Logistic Regression, Random Forest and XGBoost with stratified 5-fold CV.
   SMOTE runs inside each training fold only, so synthetic rows never leak into validation.
3. Tune the XGBoost model with a randomized search (same 5 folds, scored on ROC-AUC).
4. Pick a decision threshold from out-of-fold predictions on the training set.
5. Refit on the full training set and report once on the untouched test set.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import (
    CATEGORICAL, FIGURES, ID_COL, MODELS, N_FOLDS, NUMERIC, RANDOM_STATE, REPORTS,
    TARGET, TEST_SIZE,
)
from data import build_features


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])


def make_pipeline(model) -> Pipeline:
    return Pipeline([
        ("prep", preprocessor()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", model),
    ])


def candidate_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, C=1.0),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE),
        "xgboost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, eval_metric="logloss",
            n_jobs=-1, random_state=RANDOM_STATE),
    }


def metrics_at(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
    }


TARGET_RECALL = 0.78


def best_threshold(y_true, proba, target_recall=TARGET_RECALL) -> float:
    """Operating point for the retention team: the highest threshold that still catches at
    least `target_recall` of churners. A higher threshold means fewer customers to contact,
    so among all thresholds that meet the recall target this one has the best precision.
    Chosen on out-of-fold training predictions, never on the test set."""
    grid = np.arange(0.05, 0.95, 0.005)
    ok = [t for t in grid if recall_score(y_true, (proba >= t).astype(int)) >= target_recall]
    return float(max(ok))


def main() -> None:
    for d in (REPORTS, FIGURES, MODELS):
        d.mkdir(parents=True, exist_ok=True)

    df = build_features()
    X = df[CATEGORICAL + NUMERIC]
    y = df[TARGET]
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df[ID_COL], test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"Train {len(X_train)} / test {len(X_test)} customers, "
          f"churn rate {y.mean():.3f}")

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
               "recall": "recall", "precision": "precision", "f1": "f1"}

    # 1. Benchmark
    rows = []
    for name, model in candidate_models().items():
        res = cross_validate(make_pipeline(model), X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name}
        for k in scoring:
            row[f"{k}_mean"] = round(res[f"test_{k}"].mean(), 4)
            row[f"{k}_std"] = round(res[f"test_{k}"].std(), 4)
        rows.append(row)
        print(f"{name:20s} ROC-AUC {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}  "
              f"recall@0.5 {row['recall_mean']:.3f}")
    bench = pd.DataFrame(rows)
    bench.to_csv(REPORTS / "cv_benchmark.csv", index=False)

    # 2. Tune XGBoost
    search = RandomizedSearchCV(
        make_pipeline(XGBClassifier(eval_metric="logloss", n_jobs=-1,
                                    random_state=RANDOM_STATE)),
        param_distributions={
            "model__n_estimators": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(2, 7),
            "model__min_child_weight": randint(1, 10),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__reg_lambda": loguniform(0.1, 10),
        },
        n_iter=40, scoring="roc_auc", cv=cv, random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    tuned_cv_auc = float(search.best_score_)
    best_params = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v))
                   for k, v in search.best_params_.items()}
    print(f"Tuned XGBoost CV ROC-AUC {tuned_cv_auc:.4f} with {best_params}")
    best = search.best_estimator_

    # 3. Threshold from out-of-fold predictions (training data only)
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thr = best_threshold(y_train, oof)
    oof_metrics = metrics_at(y_train, oof, thr)
    print(f"Chosen threshold {thr:.3f} (highest with out-of-fold recall >= {TARGET_RECALL})")

    # 4. Final model, evaluated once on the held-out test set
    best.fit(X_train, y_train)
    proba_test = best.predict_proba(X_test)[:, 1]
    test_default = metrics_at(y_test, proba_test, 0.5)
    test_tuned = metrics_at(y_test, proba_test, thr)
    print("Test @0.50:", test_default)
    print(f"Test @{thr:.2f}:", test_tuned)

    # Logistic regression on the test set too, as a simple baseline to compare against
    lr = make_pipeline(candidate_models()["logistic_regression"]).fit(X_train, y_train)
    lr_test = metrics_at(y_test, lr.predict_proba(X_test)[:, 1], 0.5)

    results = {
        "dataset": {"rows": int(len(df)), "churn_rate": round(float(y.mean()), 4),
                    "train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
        "cv_benchmark": rows,
        "xgboost_tuning": {"cv_roc_auc": round(tuned_cv_auc, 4), "best_params": best_params,
                           "n_iter": 40},
        "threshold": {"method": f"highest threshold with recall >= {TARGET_RECALL} on 5-fold out-of-fold predictions (train only)",
                      "value": round(thr, 3), "oof_metrics": oof_metrics},
        "test_xgboost_default_threshold": test_default,
        "test_xgboost_tuned_threshold": test_tuned,
        "test_logistic_regression_baseline": lr_test,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    joblib.dump({"model": best, "threshold": thr, "features": CATEGORICAL + NUMERIC},
                MODELS / "xgb_churn.joblib")

    # Figures
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, proba_test, name="Tuned XGBoost", ax=ax)
    RocCurveDisplay.from_predictions(y_test, lr.predict_proba(X_test)[:, 1],
                                     name="Logistic Regression", ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curve on held-out test set")
    fig.tight_layout(); fig.savefig(FIGURES / "roc_test.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, (proba_test >= thr).astype(int)),
                           display_labels=["Stays", "Churns"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"Test confusion matrix @ {thr:.2f}")
    fig.tight_layout(); fig.savefig(FIGURES / "confusion_test.png", dpi=150); plt.close(fig)

    # Save the test split for the SHAP and scoring scripts
    test = X_test.copy(); test[ID_COL] = id_test.values; test[TARGET] = y_test.values
    test.to_csv(REPORTS / "test_split.csv", index=False)


if __name__ == "__main__":
    main()
