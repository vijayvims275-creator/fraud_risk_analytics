import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = BASE_DIR / "models" / "fraud_model.joblib"


def explain_model():

    data = joblib.load(MODEL_FILE)

    model = data["models"]["Random Forest"]
    feature_names = data["feature_names"]

    importance = model.feature_importances_

    results = sorted(
        zip(feature_names, importance),
        key=lambda x: x[1],
        reverse=True
    )

    print("\nTOP FRAUD DETECTION INDICATORS")

    for feature, score in results[:10]:
        print(f"{feature}: {score:.4f}")


if __name__ == "__main__":
    explain_model()