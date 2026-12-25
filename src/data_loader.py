import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"


def inspect_transactions():
    file_path = DATA_DIR / "transactions.csv"

    total_rows = 0
    fraud_counts = {0: 0, 1: 0}
    missing_values = None

    print("\nINSPECTING TRANSACTION DATASET")

    for chunk in pd.read_csv(file_path, chunksize=100000):
        total_rows += len(chunk)

        counts = chunk["isFraud"].value_counts()
        fraud_counts[0] += int(counts.get(0, 0))
        fraud_counts[1] += int(counts.get(1, 0))

        current_missing = chunk.isnull().sum()

        if missing_values is None:
            missing_values = current_missing
        else:
            missing_values += current_missing

    print("\nTotal transactions:", total_rows)
    print("Legitimate:", fraud_counts[0])
    print("Fraudulent:", fraud_counts[1])
    print("\nMissing values:")
    print(missing_values)


def inspect_customers():
    file_path = DATA_DIR / "customers.csv"

    print("\nCUSTOMER DATASET SUMMARY")

    df = pd.read_csv(file_path)

    print("Total customer records:", len(df))
    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())


if __name__ == "__main__":
    inspect_transactions()
    inspect_customers()