import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from preprocessing import preprocess_transactions

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "transactions.csv"
MODEL_DIR = BASE_DIR / "models"


def train_models():

    print("Loading transaction data in batches...")

    samples = []

    for chunk in pd.read_csv(DATA_FILE, chunksize=100000):
        samples.append(
            chunk.sample(
                n=min(2000, len(chunk)),
                random_state=42
            )
        )

    df = pd.concat(samples, ignore_index=True)

    print("Sample size:", len(df))

    X, y = preprocess_transactions(df)

    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("Not enough fraud examples for model training.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining Logistic Regression...")

    logistic_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=300
        ))
    ])

    logistic_model.fit(X_train, y_train)

    print("Training Random Forest...")

    random_forest = RandomForestClassifier(
        n_estimators=50,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    random_forest.fit(X_train, y_train)

    MODEL_DIR.mkdir(exist_ok=True)

    joblib.dump({
        "models": {
            "Logistic Regression": logistic_model,
            "Random Forest": random_forest
        },
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": list(X.columns)
    }, MODEL_DIR / "fraud_model.joblib")

    print("\nBoth models trained successfully!")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Saved: models/fraud_model.joblib")


if __name__ == "__main__":
    train_models()