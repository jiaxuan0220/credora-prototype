from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BUNDLE_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "nb_bundle.joblib"
_CACHE = None

BASE_FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def _load_bundle() -> dict:
    global _CACHE
    if _CACHE is None:
        if not BUNDLE_PATH.exists():
            raise FileNotFoundError(f"Naive Bayes model bundle not found at {BUNDLE_PATH}")
        _CACHE = joblib.load(BUNDLE_PATH)
    return _CACHE


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate exact Task 4 feature engineering on raw 23 customer features."""
    df_fe = df.copy()
    for col in BASE_FEATURES:
        if col not in df_fe.columns:
            raise ValueError(f"Missing required input feature: {col}")
        df_fe[col] = pd.to_numeric(df_fe[col], errors="raise")

    df_fe["UTILIZATION_RATIO_1"] = df_fe["BILL_AMT1"] / (df_fe["LIMIT_BAL"] + 1)
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    df_fe["AVG_PAY_DELAY"] = df_fe[pay_cols].mean(axis=1)
    df_fe["PAY_RATIO_1"] = df_fe["PAY_AMT1"] / (df_fe["BILL_AMT2"].abs() + 1)
    return df_fe


def predict_customers(features) -> pd.DataFrame:
    """
    Standardized model adapter returning the exact 6-column DataFrame required
    by the shared prediction runner without rounding probabilities or thresholds.
    """
    bundle = _load_bundle()

    if isinstance(features, dict):
        raw_df = pd.DataFrame([features])
    elif isinstance(features, pd.DataFrame):
        raw_df = features.copy()
    else:
        raw_df = pd.DataFrame(list(features))

    df_fe = _engineer_features(raw_df)
    X_ordered = df_fe[bundle["feature_columns"]]

    X_power = bundle["power"].transform(X_ordered)
    X_scaled = bundle["scaler"].transform(X_power)
    probs = bundle["model"].predict_proba(X_scaled)[:, 1]
    threshold = float(bundle["threshold"])

    preds = (probs >= threshold).astype(int)
    labels = np.where(preds == 1, "Default", "Non-default")

    return pd.DataFrame(
        {
            "model_id": "naive_bayes",
            "prediction": preds,
            "label": labels,
            "score": probs.astype(float),
            "score_type": "probability",
            "threshold": threshold,
        }
    )
