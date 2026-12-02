from careops_ai.data import generate_synthetic_healthcare_data
from careops_ai.monitor import drift_report


def test_drift_report_returns_all_features():
    reference = generate_synthetic_healthcare_data(rows=200, seed=3)
    current = generate_synthetic_healthcare_data(rows=200, seed=4)
    report = drift_report(reference, current)
    assert len(report) == 8
    assert {"feature", "psi", "status"}.issubset(report.columns)
