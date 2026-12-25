import pandas as pd
from pathlib import Path
from feature_engineering import create_features

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "transactions.csv"


def preprocess_transactions(df):

    print("Starting preprocessing...")

    # Create additional features
    df = create_features(df)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove identifier and leakage columns
    df = df.drop(
        columns=["nameOrig", "nameDest", "isFlaggedFraud"]
    )

    # Encode transaction type
    df = pd.get_dummies(
        df,
        columns=["type"],
        dtype=int
    )

    # Separate features and target
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]

    print("\nPreprocessing completed!")
    print("Feature shape:", X.shape)
    print("Fraud distribution:")
    print(y.value_counts())

    return X, y


if __name__ == "__main__":

    print("Loading sample transactions...")

    df = pd.read_csv(DATA_FILE, nrows=10000)

    X, y = preprocess_transactions(df)