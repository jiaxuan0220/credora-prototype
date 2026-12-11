import importlib
import sys
from pathlib import Path
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
UTILS_DIR = APP_DIR / "utils"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_COLUMNS = ["model_id", "prediction", "label", "score", "score_type", "threshold"]

MODEL_SPECS = [
    {
        "model_id": "svm",
        "model_name": "SVM",
        "adapter_file": "svm_predict.py",
        "owner": "Jia Xuan",
    },
    {
        "model_id": "ann",
        "model_name": "ANN",
        "adapter_file": "ann_predict.py",
        "owner": "Le Yi",
    },
    {
        "model_id": "naive_bayes",
        "model_name": "Naive Bayes",
        "adapter_file": "nb_predict.py",
        "owner": "Sydney",
    },
    {
        "model_id": "decision_tree",
        "model_name": "Decision Tree",
        "adapter_file": "dt_predict.py",
        "owner": "Xin Lun",
    },
]

_SAMPLE_CUSTOMER = pd.DataFrame(
    [
        {
            "LIMIT_BAL": 200000.0,
            "SEX": 2,
            "EDUCATION": 2,
            "MARRIAGE": 1,
            "AGE": 35,
            "PAY_0": 0,
            "PAY_2": 0,
            "PAY_3": 0,
            "PAY_4": 0,
            "PAY_5": 0,
            "PAY_6": 0,
            "BILL_AMT1": 50000.0,
            "BILL_AMT2": 48000.0,
            "BILL_AMT3": 45000.0,
            "BILL_AMT4": 40000.0,
            "BILL_AMT5": 35000.0,
            "BILL_AMT6": 30000.0,
            "PAY_AMT1": 5000.0,
            "PAY_AMT2": 5000.0,
            "PAY_AMT3": 5000.0,
            "PAY_AMT4": 5000.0,
            "PAY_AMT5": 5000.0,
            "PAY_AMT6": 5000.0,
        }
    ]
)


def _load_adapter_module(model_id: str, adapter_path: Path):
    module_name = f"app.utils.{adapter_path.stem}"
    return importlib.import_module(module_name)


def get_model_registry() -> dict:
    """
    Build registry by resolving adapter paths relative to this file and
    verifying artifact loading + dummy inference before marking ready.
    """
    registry = {}
    for item in MODEL_SPECS:
        mid = item["model_id"]
        adapter_path = (UTILS_DIR / item["adapter_file"]).resolve()
        entry = {
            "model_id": mid,
            "model_name": item["model_name"],
            "owner": item["owner"],
            "adapter_path": str(adapter_path),
            "ready": False,
            "status": "pending",
            "predict_customers": None,
            "error": None,
        }

        if not adapter_path.exists():
            entry["error"] = f"Adapter not found: {adapter_path.name}"
            registry[mid] = entry
            continue

        try:
            module = _load_adapter_module(mid, adapter_path)
            if not hasattr(module, "predict_customers") or not callable(module.predict_customers):
                raise AttributeError(f"{adapter_path.name} does not define callable predict_customers()")

            # Verify model artifact loading & valid inference on a sample customer
            probe_out = module.predict_customers(_SAMPLE_CUSTOMER.copy())
            if not isinstance(probe_out, pd.DataFrame):
                raise TypeError(f"Expected DataFrame from predict_customers(), got {type(probe_out).__name__}")
            missing_cols = [c for c in REQUIRED_COLUMNS if c not in probe_out.columns]
            if missing_cols:
                raise ValueError(f"Missing required output columns: {missing_cols}")

            entry["ready"] = True
            entry["status"] = "ready"
            entry["predict_customers"] = module.predict_customers
        except Exception as exc:
            entry["ready"] = False
            entry["status"] = "pending"
            entry["error"] = f"{type(exc).__name__}: {exc}"

        registry[mid] = entry

    return registry
