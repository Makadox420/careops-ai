import pandas as pd

from careops_ai.config import FEATURE_COLUMNS, FEATURE_IMPORTANCE_PATH


def save_feature_importance(model) -> pd.DataFrame:
    classifier = model.named_steps["classifier"]
    coefficients = classifier.coef_[0]
    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "coefficient": coefficients,
            "absolute_importance": abs(coefficients),
        }
    ).sort_values("absolute_importance", ascending=False)
    importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    return importance
