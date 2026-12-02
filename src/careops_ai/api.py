import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from careops_ai.config import FEATURE_COLUMNS, MODEL_PATH
from careops_ai.validate import validate_dataset

app = FastAPI(title="CareOps AI", version="0.1.0")


class PatientRiskRequest(BaseModel):
    age: int = Field(ge=18, le=100)
    bmi: float = Field(ge=10, le=70)
    glucose: float = Field(ge=40, le=400)
    systolic_bp: float = Field(ge=60, le=260)
    cholesterol: float = Field(ge=80, le=450)
    smoker: int = Field(ge=0, le=1)
    prior_admissions: int = Field(ge=0, le=30)
    exercise_minutes_week: float = Field(ge=0, le=1000)


@app.get("/health")
def health():
    return {"status": "ok", "model_available": MODEL_PATH.exists()}


@app.post("/predict")
def predict(payload: PatientRiskRequest):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model is not trained yet")

    model = joblib.load(MODEL_PATH)
    frame = pd.DataFrame([payload.model_dump()])[FEATURE_COLUMNS]
    errors = validate_dataset(frame, require_target=False)
    if errors:
        raise HTTPException(status_code=422, detail=errors)

    probability = float(model.predict_proba(frame)[0, 1])
    label = int(probability >= 0.5)
    return {
        "high_risk": label,
        "risk_probability": round(probability, 4),
        "review_required": probability >= 0.35,
        "message": "Educational output only. Not for clinical decision making.",
    }
