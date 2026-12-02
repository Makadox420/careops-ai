import pandas as pd

from careops_ai.data import generate_synthetic_healthcare_data
from careops_ai.validate import validate_dataset


def test_valid_dataset_passes_validation():
    df = generate_synthetic_healthcare_data(rows=20, seed=2)
    assert validate_dataset(df) == []


def test_invalid_dataset_fails_validation():
    df = generate_synthetic_healthcare_data(rows=20, seed=2)
    df.loc[0, "age"] = 9
    errors = validate_dataset(df)
    assert any("age" in error for error in errors)
