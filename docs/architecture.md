# Architecture

CareOps AI follows a compact production-style machine learning workflow.

```mermaid
flowchart TD
    A["Synthetic or public healthcare data"] --> B["Validation"]
    B --> C["Training"]
    C --> D["Evaluation"]
    D --> E["API serving"]
    D --> F["Monitoring"]
```

## Components

| Component | Role |
|---|---|
| Data generation | Creates a healthcare-style dataset for local development |
| Validation | Checks schema, nulls, and expected ranges |
| Training | Trains a logistic regression risk model |
| Evaluation | Reports classification metrics and confusion matrix |
| API | Serves predictions through FastAPI |
| Monitoring | Compares feature distributions using PSI |

## Human Review Boundary

The API flags cases for review when risk probability is above a conservative threshold. This supports the project principle that AI should assist decisions, not replace professional judgment.
