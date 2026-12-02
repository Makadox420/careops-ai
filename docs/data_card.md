# Data Card

## Dataset

Synthetic healthcare-style dataset generated locally.

## Purpose

The dataset supports development of the CareOps AI portfolio project without using protected health information or requiring external downloads.

## Features

| Feature | Description |
|---|---|
| age | Patient age |
| bmi | Body mass index |
| glucose | Blood glucose measurement |
| systolic_bp | Systolic blood pressure |
| cholesterol | Cholesterol measurement |
| smoker | Binary smoking status |
| prior_admissions | Count of prior admissions |
| exercise_minutes_week | Weekly exercise minutes |
| high_risk | Synthetic binary risk label |

## Data Quality Checks

- Required columns
- Null values
- Numeric ranges
- Binary target values

## Limitations

Synthetic data is useful for engineering demonstration, but it cannot prove real-world clinical effectiveness. A future version should use a reputable public healthcare dataset and include stronger fairness, privacy, and bias analysis.
