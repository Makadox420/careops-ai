import numpy as np
import pandas as pd

from careops_ai.config import FEATURE_COLUMNS, TARGET_COLUMN


def generate_synthetic_healthcare_data(rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a healthcare-style dataset for portfolio use."""
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 90, size=rows)
    bmi = rng.normal(28, 6, size=rows).clip(16, 55)
    glucose = rng.normal(112, 32, size=rows).clip(65, 260)
    systolic_bp = rng.normal(126, 18, size=rows).clip(85, 210)
    cholesterol = rng.normal(195, 38, size=rows).clip(110, 330)
    smoker = rng.binomial(1, 0.22, size=rows)
    prior_admissions = rng.poisson(0.7, size=rows).clip(0, 7)
    exercise_minutes_week = rng.normal(105, 75, size=rows).clip(0, 420)

    risk_score = (
        0.035 * (age - 45)
        + 0.075 * (bmi - 27)
        + 0.025 * (glucose - 105)
        + 0.02 * (systolic_bp - 120)
        + 0.012 * (cholesterol - 190)
        + 0.85 * smoker
        + 0.55 * prior_admissions
        - 0.006 * exercise_minutes_week
        + rng.normal(0, 1.15, size=rows)
    )
    probability = 1 / (1 + np.exp(-risk_score / 3.2))
    high_risk = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "age": age,
            "bmi": bmi.round(1),
            "glucose": glucose.round(1),
            "systolic_bp": systolic_bp.round(1),
            "cholesterol": cholesterol.round(1),
            "smoker": smoker,
            "prior_admissions": prior_admissions,
            "exercise_minutes_week": exercise_minutes_week.round(1),
            TARGET_COLUMN: high_risk,
        }
    )


def split_features_target(df: pd.DataFrame):
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN]
