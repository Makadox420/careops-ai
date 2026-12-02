import json

import joblib
from sklearn.metrics import classification_report, confusion_matrix

from careops_ai.config import MODEL_PATH
from careops_ai.data import generate_synthetic_healthcare_data, split_features_target
from careops_ai.validate import raise_if_invalid


def evaluate_model(rows: int = 500, seed: int = 99) -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact not found. Run python -m careops_ai.train first.")

    model = joblib.load(MODEL_PATH)
    df = generate_synthetic_healthcare_data(rows=rows, seed=seed)
    raise_if_invalid(df)
    x, y = split_features_target(df)
    predictions = model.predict(x)

    return {
        "classification_report": classification_report(y, predictions, output_dict=True),
        "confusion_matrix": confusion_matrix(y, predictions).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_model(), indent=2))
