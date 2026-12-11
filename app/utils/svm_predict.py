"""Predict next-month default with the saved SVM pipeline."""

from functools import lru_cache
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from .input_schema import FEATURE_COLUMNS

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "svm_model.joblib"


@lru_cache(maxsize=1)
def _load_svm_model():
    # Load the fitted pipeline only when SVM is first requested.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        bundle = joblib.load(MODEL_PATH)

    pipeline = bundle["pipeline"]
    threshold = bundle["threshold"]

    if bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError("The SVM bundle requires its saved scikit-learn version.")
    if tuple(bundle["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError("The SVM bundle does not match the shared predictor order.")
    if tuple(pipeline.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("The fitted SVM expects a different predictor order.")
    if list(pipeline.classes_) != [0, 1] or not np.isfinite(threshold):
        raise ValueError("The SVM bundle has unexpected classes or an invalid threshold.")

    return pipeline, threshold


def predict_customers(features):
    """Return one SVM result per validated customer."""
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("Provide a non-empty pandas DataFrame.")
    if tuple(features.columns) != FEATURE_COLUMNS:
        raise ValueError("Provide all 23 predictors in the shared schema order.")

    pipeline, threshold = _load_svm_model()
    scores = pipeline.decision_function(features)
    if scores.shape != (len(features),) or not np.isfinite(scores).all():
        raise ValueError("The SVM returned invalid decision scores.")

    # Apply the same saved decision rule as the notebook.
    predictions = (scores >= threshold).astype(int)

    return pd.DataFrame({
        "model_id": "svm",
        "prediction": predictions,
        "label": np.where(predictions == 1, "Default", "Non-default"),
        "score": scores,
        "score_type": "decision_score",
        "threshold": threshold,
    }, index=features.index)