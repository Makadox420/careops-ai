# Model Card

## Model Name

CareOps AI baseline risk model

## Intended Use

Educational portfolio demonstration of healthcare-style risk prediction with data validation, monitoring, and explainability.

## Not Intended Use

This model must not be used for clinical diagnosis, treatment decisions, insurance decisions, or any real patient care workflow.

## Model Type

Logistic regression with standardized numeric features.

## Inputs

- Age
- BMI
- Glucose
- Systolic blood pressure
- Cholesterol
- Smoking status
- Prior admissions
- Exercise minutes per week

## Output

- Binary high-risk label
- Risk probability
- Review-required flag

## Evaluation

The current version evaluates accuracy, F1 score, ROC AUC, and confusion matrix on synthetic healthcare-style data.

## Limitations

- Synthetic data does not represent real patient populations
- No clinical validation has been performed
- No privacy, security, or regulatory review has been completed
- Demographic fairness analysis requires a dataset with demographic fields

## Monitoring Plan

Use population stability index to detect feature drift between reference data and current data. Any drift alert should trigger human review before continued use.
