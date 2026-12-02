import pandas as pd

from careops_ai.config import FEATURE_COLUMNS


def population_stability_index(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    breaks = expected.quantile([i / buckets for i in range(buckets + 1)]).drop_duplicates()
    expected_bins = pd.cut(expected, bins=breaks, include_lowest=True)
    actual_bins = pd.cut(actual, bins=breaks, include_lowest=True)

    expected_pct = expected_bins.value_counts(normalize=True, sort=False).replace(0, 0.0001)
    actual_pct = actual_bins.value_counts(normalize=True, sort=False).replace(0, 0.0001)
    actual_pct = actual_pct.reindex(expected_pct.index, fill_value=0.0001)

    psi = ((actual_pct - expected_pct) * (actual_pct / expected_pct).apply(lambda x: __import__("math").log(x))).sum()
    return round(float(psi), 4)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURE_COLUMNS:
        psi = population_stability_index(reference[feature], current[feature])
        rows.append(
            {
                "feature": feature,
                "psi": psi,
                "status": "review" if psi >= 0.2 else "stable",
            }
        )
    return pd.DataFrame(rows)
