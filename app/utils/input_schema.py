"""Shared input schema for the credit card prediction app."""

ID_COLUMN = "ID"
TARGET_COLUMN = "default payment next month"

PAY_STATUS_COLUMNS = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
BILL_AMOUNT_COLUMNS = tuple(f"BILL_AMT{month}" for month in range(1, 7))
PAYMENT_AMOUNT_COLUMNS = tuple(f"PAY_AMT{month}" for month in range(1, 7))

# Keep the same predictor order as X_train.csv.
FEATURE_COLUMNS = (
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *PAY_STATUS_COLUMNS,
    *BILL_AMOUNT_COLUMNS,
    *PAYMENT_AMOUNT_COLUMNS,
)

FEATURE_DTYPES = {column: "int64" for column in FEATURE_COLUMNS}

CATEGORY_CODES = {
    "SEX": (1, 2),
    "EDUCATION": (0, 1, 2, 3, 4),
    "MARRIAGE": (0, 1, 2, 3),
    **{column: tuple(range(-2, 10)) for column in PAY_STATUS_COLUMNS},
}

# Bounds are inclusive. None means Task 2 sets no bound on that side.
NUMERIC_RANGES = {
    "LIMIT_BAL": (1, None),
    "AGE": (18, 100),
    **{column: (None, None) for column in BILL_AMOUNT_COLUMNS},
    **{column: (0, None) for column in PAYMENT_AMOUNT_COLUMNS},
}