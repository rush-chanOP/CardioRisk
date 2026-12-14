from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
CATEGORICAL_COLUMNS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
NUMERIC_COLUMNS = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS]


def normalise_uci_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.rename(columns={"thalachh": "thalach", "exang": "exang", "num": "target"}).copy()
    missing = [column for column in FEATURE_COLUMNS if column not in renamed.columns]
    if missing:
        raise ValueError(f"Dataset is missing required UCI columns: {', '.join(missing)}")
    return renamed


def input_frame(values: dict) -> pd.DataFrame:
    return pd.DataFrame([{key: values.get(key) for key in FEATURE_COLUMNS}])
