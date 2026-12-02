import pandas as pd

from careops_ai.config import FEATURE_COLUMNS, TARGET_COLUMN


RANGES = {
    "age": (18, 100),
    "bmi": (10, 70),
    "glucose": (40, 400),
    "systolic_bp": (60, 260),
    "cholesterol": (80, 450),
    "smoker": (0, 1),
    "prior_admissions": (0, 30),
    "exercise_minutes_week": (0, 1000),
}


def validate_dataset(df: pd.DataFrame, require_target: bool = True) -> list[str]:
    errors: list[str] = []
    required = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])

    missing = [column for column in required if column not in df.columns]
    if missing:
        errors.append(f"Missing columns: {', '.join(missing)}")
        return errors

    if df[required].isna().any().any():
        errors.append("Dataset contains null values in required columns")

    for column, (lower, upper) in RANGES.items():
        invalid = ~df[column].between(lower, upper)
        if invalid.any():
            errors.append(f"{column} has {int(invalid.sum())} value(s) outside expected range")

    if require_target and not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        errors.append("Target column must contain only 0 or 1")

    return errors


def raise_if_invalid(df: pd.DataFrame, require_target: bool = True) -> None:
    errors = validate_dataset(df, require_target=require_target)
    if errors:
        raise ValueError("; ".join(errors))
