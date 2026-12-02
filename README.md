# CareOps AI

Reliable healthcare risk prediction and monitoring platform for AI/MLOps portfolio evidence.

CareOps AI demonstrates how a healthcare machine learning system can be built with production-readiness in mind: data validation, baseline modeling, explainability, drift monitoring, API serving, tests, and documentation.

## Why This Project Matters

Healthcare AI systems need more than model accuracy. They need clear data assumptions, measurable performance, explainable predictions, monitoring after deployment, and human review boundaries. CareOps AI is designed to show those practices in a compact, reviewable project.

## Current Version

This first version uses a synthetic healthcare-style dataset so the project can run without external downloads. The data simulates patient risk factors such as age, BMI, glucose level, blood pressure, cholesterol, smoking status, prior admissions, and exercise level. The target is a binary high-risk flag.

Future versions can replace the synthetic dataset with public healthcare data such as the CDC diabetes indicators dataset or UCI Heart Disease dataset.

## Features

- Synthetic healthcare data generation
- Data validation checks
- Baseline logistic regression model
- Evaluation metrics
- Feature importance output
- Simple prediction API
- Drift monitoring utilities
- Model card and data card
- CI-ready tests

## Project Structure

```text
careops-ai/
  README.md
  requirements.txt
  docs/
    architecture.md
    data_card.md
    impact_statement.md
    model_card.md
  src/
    careops_ai/
      api.py
      config.py
      data.py
      evaluate.py
      explain.py
      monitor.py
      train.py
      validate.py
  tests/
    test_data.py
    test_monitor.py
    test_validate.py
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m careops_ai.train
python -m careops_ai.evaluate
```

For local imports without installing the package:

```bash
export PYTHONPATH=src
python -m careops_ai.train
```

## Run Tests

```bash
export PYTHONPATH=src
pytest
```

## API

```bash
export PYTHONPATH=src
uvicorn careops_ai.api:app --reload
```

Example payload:

```json
{
  "age": 58,
  "bmi": 31.2,
  "glucose": 148,
  "systolic_bp": 142,
  "cholesterol": 221,
  "smoker": 1,
  "prior_admissions": 2,
  "exercise_minutes_week": 45
}
```

## Evidence Value

CareOps AI supports an EB-2 NIW profile by showing applied work in:

- Healthcare AI decision support
- Trustworthy ML deployment
- Model monitoring
- Data validation
- Explainability
- Human-supervised AI workflows

## Important Limitation

This project is an educational and portfolio system. It is not a medical device, diagnostic tool, or clinical recommendation engine. Any real healthcare use would require clinical validation, privacy review, regulatory review, security testing, and professional oversight.
