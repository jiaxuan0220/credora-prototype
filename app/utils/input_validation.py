"""Validate one customer against the shared input schema."""
from decimal import Decimal, InvalidOperation
from numbers import Integral

import pandas as pd

from .input_schema import CATEGORY_CODES, FEATURE_COLUMNS, FEATURE_DTYPES, NUMERIC_RANGES

INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1


def _parse_whole_number(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None, "missing_value"

    if isinstance(value, bool):
        return None, "boolean_value"

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None, "missing_value"
        if "_" in value:
            return None, "not_numeric"
        try:
            number = Decimal(value)
        except InvalidOperation:
            return None, "not_numeric"
    elif isinstance(value, Integral):
        number = Decimal(int(value))
    elif isinstance(value, float):
        number = Decimal.from_float(value)
    elif isinstance(value, Decimal):
        number = value
    else:
        return None, "not_numeric"

    if not number.is_finite():
        return None, "non_finite"

    # Check the fractional digits without rounding.
    _, digits, exponent = number.as_tuple()
    if exponent < 0 and any(digits[exponent:]):
        return None, "non_integer"

    if not INT64_MIN <= number <= INT64_MAX:
        return None, "int64_out_of_range"

    return int(number), None


def _schema_error(field, value):
    if field in CATEGORY_CODES:
        if value not in CATEGORY_CODES[field]:
            return "invalid_code"
        return None

    lower, upper = NUMERIC_RANGES[field]
    if (lower is not None and value < lower) or (upper is not None and value > upper):
        return "out_of_range"
    return None


def _expected_input(field):
    if field in CATEGORY_CODES:
        codes = ", ".join(str(code) for code in CATEGORY_CODES[field])
        return f"Enter one of these whole-number codes: {codes}."

    lower, upper = NUMERIC_RANGES[field]
    if lower is not None and upper is not None:
        return f"Enter a whole number from {lower} to {upper}."
    if lower is not None:
        return f"Enter a whole number of at least {lower}."
    if upper is not None:
        return f"Enter a whole number of at most {upper}."
    return "Enter a whole number. Negative values are allowed."


def validate_customer_input(fields):
    """Return the validated row and a list of errors."""
    submitted = {}
    row = {}
    errors = []

    # Keep repeated entries visible until field checks are complete.
    for field, value in fields:
        submitted.setdefault(field, []).append(value)

    for field, values in submitted.items():
        if field not in FEATURE_DTYPES:
            errors.append({
                "field": field,
                "code": "unexpected_field",
                "message": "Remove this field. Use only the 23 schema predictors.",
            })
        if len(values) > 1:
            errors.append({
                "field": field,
                "code": "duplicate_field",
                "message": "Provide this field only once.",
            })

    for field in FEATURE_COLUMNS:
        if field not in submitted:
            errors.append({
                "field": field,
                "code": "missing_field",
                "message": _expected_input(field),
            })
            continue

        values = submitted[field]
        for raw_value in values:
            value, code = _parse_whole_number(raw_value)
            if code is None:
                code = _schema_error(field, value)

            if code is not None:
                message = _expected_input(field)
                if code == "int64_out_of_range":
                    message += f" The value must fit between {INT64_MIN} and {INT64_MAX}."
                errors.append({"field": field, "code": code, "message": message})
            elif len(values) == 1:
                row[field] = value

    if errors:
        return None, errors

    features = pd.DataFrame([row], columns=FEATURE_COLUMNS).astype(FEATURE_DTYPES)
    return features, []