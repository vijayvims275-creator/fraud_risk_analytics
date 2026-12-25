import pandas as pd


def create_features(df):

    print("Starting feature engineering...")

    df = df.copy()

    # Difference in sender balance
    df["orig_balance_change"] = (
        df["oldbalanceOrg"] - df["newbalanceOrig"]
    )

    # Difference in receiver balance
    df["dest_balance_change"] = (
        df["newbalanceDest"] - df["oldbalanceDest"]
    )

    # Sender balance inconsistency
    df["orig_balance_error"] = (
        df["oldbalanceOrg"]
        - df["amount"]
        - df["newbalanceOrig"]
    )

    # Receiver balance inconsistency
    df["dest_balance_error"] = (
        df["oldbalanceDest"]
        + df["amount"]
        - df["newbalanceDest"]
    )

    # Check whether sender had zero balance
    df["zero_balance_origin"] = (
        df["oldbalanceOrg"] == 0
    ).astype(int)

    print("Feature engineering completed!")
    print("\nNew feature columns:")
    print([
        "orig_balance_change",
        "dest_balance_change",
        "orig_balance_error",
        "dest_balance_error",
        "zero_balance_origin"
    ])

    return df


if __name__ == "__main__":

    df = pd.read_csv(
        "data/transactions.csv",
        nrows=10000
    )

    result = create_features(df)

    print("\nOriginal shape:", df.shape)
    print("New shape:", result.shape)

    print("\nNew feature samples:")
    print(result.head(3).to_string(index=False))