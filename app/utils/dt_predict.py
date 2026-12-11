"""Decision Tree prediction adapter.

Follows the shared adapter interface in prototype_requirements.md (Section 7):
predict_customers(features) -> DataFrame with columns
model_id, prediction, label, score, score_type, threshold.

The model bundle (models/dt_bundle.joblib) was trained in the Task 4 Decision
Tree notebook on the shared X_train.csv (23 original predictors). A decision
tree needs no scaling, so no separate preprocessing step is applied here.
Nothing is refitted at prediction time.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_ID = "decision_tree"
BUNDLE_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "dt_bundle.joblib"
_CACHE = None


def _load_bundle() -> dict:
    """Load the saved bundle once and reuse it."""
    global _CACHE
    if _CACHE is None:
        if not BUNDLE_PATH.exists():
            raise FileNotFoundError(f"Decision Tree model bundle not found at {BUNDLE_PATH}")
        _CACHE = joblib.load(BUNDLE_PATH)
    return _CACHE


def predict_customers(features) -> pd.DataFrame:
    """Return one result row per input row, in the original input order."""
    bundle = _load_bundle()

    if isinstance(features, dict):
        raw_df = pd.DataFrame([features])
    elif isinstance(features, pd.DataFrame):
        raw_df = features.copy()
    else:
        raw_df = pd.DataFrame(list(features))

    columns = bundle["feature_columns"]
    missing = [c for c in columns if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing required input feature(s): {missing}")

    X = raw_df[columns].apply(pd.to_numeric, errors="raise")

    scores = bundle["model"].predict_proba(X)[:, 1]
    threshold = float(bundle["threshold"])
    preds = (scores >= threshold).astype(int)
    labels = np.where(preds == 1, "Default", "Non-default")

    return pd.DataFrame(
        {
            "model_id": MODEL_ID,
            "prediction": preds,
            "label": labels,
            "score": scores.astype(float),
            "score_type": "probability",
            "threshold": threshold,
        }
    )
