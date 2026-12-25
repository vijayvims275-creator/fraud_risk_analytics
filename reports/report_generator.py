from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = BASE_DIR / "models" / "fraud_model.joblib"
REPORT_DIR = BASE_DIR / "reports"


def generate_report() -> dict:
    artifact = joblib.load(MODEL_FILE)
    X_test = artifact["X_test"]
    y_test = artifact["y_test"]

    report = {}
    for name, model in artifact["models"].items():
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        report[name] = {
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
            "pr_auc": float(average_precision_score(y_test, probabilities)),
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=[0, 1]
            ).tolist(),
        }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = REPORT_DIR / "model_evaluation.json"
    output_file.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(f"Report saved: {output_file}")
    return report


if __name__ == "__main__":
    generate_report()