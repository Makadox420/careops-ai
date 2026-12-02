from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "risk_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH = ARTIFACT_DIR / "feature_importance.csv"

FEATURE_COLUMNS = [
    "age",
    "bmi",
    "glucose",
    "systolic_bp",
    "cholesterol",
    "smoker",
    "prior_admissions",
    "exercise_minutes_week",
]

TARGET_COLUMN = "high_risk"
