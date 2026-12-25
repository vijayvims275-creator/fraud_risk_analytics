import sqlite3
import pandas as pd

from pathlib import Path

# Database location
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "fraudguard.db"


# 1. CONNECT TO DATABASE
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


# 2. CREATE TRANSACTIONS TABLE
def create_table():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id TEXT PRIMARY KEY,
            amount REAL,
            risk_score REAL,
            risk_level TEXT,
            actual_status TEXT,
            predicted_status TEXT,
            review_status TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


# 3. SAVE TRANSACTIONS
def save_transactions(df):

    if df.empty:
        return 0

    conn = get_connection()

    cursor = conn.cursor()

    saved_count = 0

    for _, row in df.iterrows():

        amount = row.get("amount", None)

        if pd.isna(amount):
            amount = None

        cursor.execute("""
            INSERT OR IGNORE INTO transactions (
                transaction_id,
                amount,
                risk_score,
                risk_level,
                actual_status,
                predicted_status,
                review_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            str(row["Transaction ID"]),
            amount,
            float(row["Risk Score"]),
            str(row["Risk Level"]),
            str(row["Actual Status"]),
            str(row["Predicted Status"]),
            str(row["Review Status"])
        ))

        saved_count += cursor.rowcount

    conn.commit()
    conn.close()

    return saved_count


# 4. RETRIEVE TRANSACTIONS
def get_transactions():

    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM transactions ORDER BY created_at DESC",
        conn
    )

    conn.close()

    return df


# 5. UPDATE REVIEW STATUS
def update_review_status(transaction_id, status):

    allowed_statuses = [
        "Pending Review",
        "Under Review",
        "Approved",
        "Confirmed Fraud"
    ]

    if status not in allowed_statuses:
        raise ValueError("Invalid review status")

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        UPDATE transactions
        SET review_status = ?
        WHERE transaction_id = ?
    """, (status, transaction_id))

    updated = cursor.rowcount

    conn.commit()
    conn.close()

    return updated


# 6. DATABASE RECORD COUNT
def get_transaction_count():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        "SELECT COUNT(*) FROM transactions"
    )

    count = cursor.fetchone()[0]

    conn.close()

    return count


# 7. DELETE ALL RECORDS
def clear_transactions():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("DELETE FROM transactions")

    conn.commit()
    conn.close()