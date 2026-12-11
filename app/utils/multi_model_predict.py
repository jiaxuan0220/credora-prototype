"""Run selected model adapters on one validated customer."""
from math import isfinite
from numbers import Integral, Real
import pandas as pd
from .input_schema import FEATURE_COLUMNS

PREDICTION_COLUMNS = ["model_id", "prediction", "label", "score", "score_type", "threshold"]
STATUS_COLUMNS = ["model_id", "status", "message"]
LABELS = {0: "Non-default", 1: "Default"}


def _is_valid_result(result, model_id):
    if not isinstance(result, pd.DataFrame):
        return False
    if result.shape != (1, len(PREDICTION_COLUMNS)) or set(result.columns) != set(PREDICTION_COLUMNS):
        return False

    row = result.iloc[0]
    prediction = row["prediction"]
    if not isinstance(prediction, Integral) or isinstance(prediction, bool):
        return False

    if not (
        isinstance(row["model_id"], str)
        and row["model_id"] == model_id
        and prediction in LABELS
        and isinstance(row["label"], str)
        and row["label"] == LABELS[prediction]
    ):
        return False

    score_type = row["score_type"]
    if not isinstance(score_type, str) or score_type not in {"decision_score", "probability"}:
        return False

    expected_score_type = {
        "svm": "decision_score",
        "ann": "probability",
        "naive_bayes": "probability",
        "decision_tree": "probability",
    }.get(model_id, score_type)
    if score_type != expected_score_type:
        return False

    score, threshold = row["score"], row["threshold"]
    if not all(isinstance(value, Real) and not isinstance(value, bool) for value in (score, threshold)):
        return False

    try:
        if not (isfinite(score) and isfinite(threshold)):
            return False
    except OverflowError:
        return False

    if score_type == "probability" and not (0 <= score <= 1 and 0 <= threshold <= 1):
        return False

    # The saved adapters predict class 1 at or above their own threshold.
    return prediction == int(score >= threshold)


def _run_model(features, model_id, entry):
    status = entry.get("status")
    if status == "pending":
        return None, "pending", "Model is pending."
    if status != "ready":
        return None, "unavailable", "Model is unavailable."

    # Give each adapter its own copy of the validated customer.
    try:
        result = entry["predict_customers"](features.copy(deep=True))
    except Exception:
        return None, "failed", "The model adapter could not complete the prediction."

    if not _is_valid_result(result, model_id):
        return None, "failed", "The model adapter returned an invalid result."

    return result.loc[:, PREDICTION_COLUMNS], "success", ""


def run_model_predictions(features, model_ids, registry):
    """Return prediction rows and one status row per requested model."""
    if not isinstance(features, pd.DataFrame):
        raise ValueError("Pass a validated pandas DataFrame.")
    if len(features) != 1 or tuple(features.columns) != FEATURE_COLUMNS:
        raise ValueError("Pass one validated customer in the shared predictor order.")
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("Select each model only once.")

    results = []
    status_rows = []

    for model_id in model_ids:
        result, status, message = _run_model(features, model_id, registry.get(model_id, {}))
        status_rows.append({"model_id": model_id, "status": status, "message": message})
        if result is not None:
            results.append(result)

    predictions = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=PREDICTION_COLUMNS)
    statuses = pd.DataFrame(status_rows, columns=STATUS_COLUMNS)
    return predictions, statuses

def summarize_model_agreement(predictions, statuses):
    """Summarize agreement among successful model predictions."""
    requested_count = len(statuses)
    successful_count = len(predictions)
    default_count = int(predictions["prediction"].eq(1).sum())
    non_default_count = int(predictions["prediction"].eq(0).sum())

    if successful_count < 2:
        agreement = "Unavailable"
    elif default_count == successful_count:
        agreement = "All Predict Default"
    elif non_default_count == successful_count:
        agreement = "All Predict Non-default"
    else:
        agreement = "Mixed Model Predictions"

    return {
        "requested_count": requested_count,
        "successful_count": successful_count,
        "default_count": default_count,
        "non_default_count": non_default_count,
        "pending_models": statuses.loc[statuses["status"].eq("pending"), "model_id"].tolist(),
        "unavailable_models": statuses.loc[statuses["status"].eq("unavailable"), "model_id"].tolist(),
        "failed_models": statuses.loc[statuses["status"].eq("failed"), "model_id"].tolist(),
        "agreement": agreement,
    }