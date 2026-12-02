from careops_ai.config import FEATURE_COLUMNS, TARGET_COLUMN
from careops_ai.data import generate_synthetic_healthcare_data


def test_generated_data_has_expected_columns():
    df = generate_synthetic_healthcare_data(rows=25, seed=1)
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]:
        assert column in df.columns
    assert len(df) == 25
