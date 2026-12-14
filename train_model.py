from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from models.clinical_model import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS, normalise_uci_columns

ROOT = Path(__file__).resolve().parent


def synthetic_uci_data(rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Interface-only data; never use its results as clinical evidence."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "age": rng.integers(30, 82, rows), "sex": rng.integers(0, 2, rows), "cp": rng.integers(0, 4, rows),
        "trestbps": rng.normal(130, 18, rows), "chol": rng.normal(235, 48, rows), "fbs": rng.integers(0, 2, rows),
        "restecg": rng.integers(0, 3, rows), "thalach": rng.normal(150, 23, rows), "exang": rng.integers(0, 2, rows),
        "oldpeak": np.clip(rng.normal(1.0, 1.0, rows), 0, None), "slope": rng.integers(0, 3, rows),
        "ca": rng.integers(0, 4, rows), "thal": rng.integers(0, 4, rows),
    })
    logit = -6 + .06 * frame.age + .015 * frame.trestbps + .008 * frame.chol + 1.0 * frame.exang + .8 * frame.ca
    frame["target"] = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int)
    return frame


def load_uci() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=45)
    frame = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    frame = normalise_uci_columns(frame)
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce").fillna(0).astype(float).gt(0).astype(int)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-data", action="store_true", help="Use clearly labelled synthetic data only when UCI download is unavailable.")
    args = parser.parse_args()
    source = "synthetic demonstration data" if args.demo_data else "UCI Heart Disease dataset (UCI id 45)"
    if args.demo_data:
        frame = synthetic_uci_data()
    else:
        try:
            frame = load_uci()
        except ImportError as error:
            raise SystemExit("UCI download support is missing. Run `pip install -r requirements.txt`, then retry; or use `python train_model.py --demo-data` only for an interface demonstration.") from error
    x, y = frame[FEATURE_COLUMNS], frame["target"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.25, random_state=42, stratify=y)
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_COLUMNS),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_COLUMNS),
    ])
    pipeline = Pipeline([("preprocess", preprocessing), ("model", RandomForestClassifier(n_estimators=350, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1))])
    pipeline.fit(x_train, y_train)
    probability = pipeline.predict_proba(x_test)[:, 1]
    predictions = (probability >= .5).astype(int)
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probability)
    precision, recall, _ = precision_recall_curve(y_test, probability)
    metrics = {
        "data_source": source, "synthetic_data": bool(args.demo_data), "total_records": int(len(frame)), "test_records": int(len(x_test)),
        "roc_auc": float(roc_auc_score(y_test, probability)), "pr_auc": float(average_precision_score(y_test, probability)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(), "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "roc_curve": {"fpr": false_positive_rate.tolist(), "tpr": true_positive_rate.tolist()},
        "precision_recall_curve": {"precision": precision.tolist(), "recall": recall.tolist()},
        "validation_note": "Single stratified holdout split; this is not clinical validation. Patient-level grouping was unavailable in this dataset export.",
    }
    output = ROOT / "saved_models"
    output.mkdir(exist_ok=True)
    joblib.dump(pipeline, output / "clinical_risk_model.joblib")
    (output / "clinical_model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model and measured holdout metrics using {source}.")


if __name__ == "__main__":
    main()
