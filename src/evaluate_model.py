import joblib
from pathlib import Path

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = BASE_DIR / "models" / "fraud_model.joblib"


def evaluate_models():

    data = joblib.load(MODEL_FILE)

    X_test = data["X_test"]
    y_test = data["y_test"]
    models = data["models"]

    print("\nFRAUD MODEL EVALUATION")

    for name, model in models.items():

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        print("\n" + "=" * 40)
        print(name)
        print("=" * 40)

        print("Precision:", round(
            precision_score(y_test, predictions, zero_division=0), 4
        ))

        print("Recall:", round(
            recall_score(y_test, predictions, zero_division=0), 4
        ))

        print("F1 Score:", round(
            f1_score(y_test, predictions, zero_division=0), 4
        ))

        print("PR-AUC:", round(
            average_precision_score(y_test, probabilities), 4
        ))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        print("\nClassification Report:")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))


if __name__ == "__main__":
    evaluate_models()