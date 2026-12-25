import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = BASE_DIR / "models" / "fraud_model.joblib"


def calculate_risk(X):

    data = joblib.load(MODEL_FILE)
    model = data["models"]["Random Forest"]

    probabilities = model.predict_proba(X)[:, 1]

    results = pd.DataFrame({
        "Fraud_Probability": probabilities,
        "Risk_Score": (probabilities * 100).round(2)
    })

    results["Risk_Level"] = results["Risk_Score"].apply(
        lambda score:
            "High Risk" if score >= 70
            else "Medium Risk" if score >= 30
            else "Low Risk"
    )

    return results


if __name__ == "__main__":

    data = joblib.load(MODEL_FILE)
    X_test = data["X_test"].head(10)

    print(calculate_risk(X_test).to_string(index=False))