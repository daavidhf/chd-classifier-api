#!/usr/bin/env python3
"""
Train and validate the CHD risk model on individual patients.

Compares Logistic Regression and Random Forest with 5-fold stratified
cross-validation on the training set, selects the best one by ROC-AUC, scores it
once on a held-out test set and saves the model used by the API.

Run from the repository root:
    python -m src.model_validation
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# -----------------------------
# Configuration
# -----------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "02_cleaned" / "coronary_disease_clean.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

TARGET_COL = "TenYearCHD"
RANDOM_STATE = 42

# diaBP is left out because it is highly correlated with sysBP (see notebook 3).
# Values are in their original units: the scaler is part of the saved pipeline.
FEATURES = [
    "sex", "age", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp",
    "diabetes", "cigsPerDay", "totChol", "sysBP", "BMI", "heartRate", "glucose",
]


def build_models():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=20, random_state=RANDOM_STATE
            )),
        ]),
    }


def evaluate(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 3),
        "recall": round(float(recall_score(y_true, pred)), 3),
        "precision": round(float(precision_score(y_true, pred)), 3),
        "accuracy": round(float(accuracy_score(y_true, pred)), 3),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES], df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # The classes are imbalanced, so 0.5 would miss almost every case. The cut-off is the
    # CHD rate of the training set: "high risk" means above the average risk.
    threshold = float(y_train.mean())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    cv_results = {}
    for name, model in models.items():
        auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        proba = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_results[name] = evaluate(y_train, proba, threshold)
        cv_results[name]["roc_auc"] = round(float(auc.mean()), 3)
        print(f"{name} (cross-validation): {cv_results[name]}")

    best_name = max(cv_results, key=lambda k: cv_results[k]["roc_auc"])
    best_model = models[best_name].fit(X_train, y_train)
    test_results = evaluate(y_test, best_model.predict_proba(X_test)[:, 1], threshold)
    print(f"Selected model: {best_name}")
    print(f"Test set: {test_results}")

    joblib.dump({"model": best_model, "threshold": threshold, "features": FEATURES}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "selected_model": best_name,
        "patients": {"train": len(X_train), "test": len(X_test)},
        "threshold": round(threshold, 4),
        "cross_validation": cv_results,
        "test": test_results,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
