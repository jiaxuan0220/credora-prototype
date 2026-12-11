
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# 1. Model artifact path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "ann_model_k.joblib"


# 2. Load trained ANN bundle

def load_ann_bundle():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"ANN model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# 3. Generate ANN predictions

def predict_customers(features: pd.DataFrame) -> pd.DataFrame:

    bundle = load_ann_bundle()

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    threshold = bundle["threshold"]
    feature_columns = bundle["feature_columns"]

    # Arrange features in the original training order
    X = features.loc[:, feature_columns].copy()

    # Apply fitted preprocessing
    X_processed = preprocessor.transform(X)

    # Convert sparse matrix to dense array if necessary
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    # Obtain default-class probabilities
    default_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(
        X_processed
    )[:, default_index]

    # Apply the selected classification threshold
    predictions = (probabilities >= threshold).astype(int)

    # Return the shared prediction format
    return pd.DataFrame({
        "model_id": "ann",
        "prediction": predictions,
        "label": np.where(
            predictions == 1,
            "Default",
            "Non-default"
        ),
        "score": probabilities,
        "score_type": "probability",
        "threshold": threshold
    })
