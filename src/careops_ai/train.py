import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from careops_ai.config import ARTIFACT_DIR, METRICS_PATH, MODEL_PATH
from careops_ai.data import generate_synthetic_healthcare_data, split_features_target
from careops_ai.explain import save_feature_importance
from careops_ai.validate import raise_if_invalid


def train_model(rows: int = 1500, seed: int = 42) -> dict:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_healthcare_data(rows=rows, seed=seed)
    raise_if_invalid(df)
    x, y = split_features_target(df)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=seed, stratify=y
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "rows": rows,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1": round(float(f1_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "positive_rate": round(float(y.mean()), 4),
    }

    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_feature_importance(model)
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_model(), indent=2))
