import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "fraud_model.joblib"

st.set_page_config(
    page_title="Fraud Risk Analytics",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

if not MODEL_FILE.exists():
    st.error("Model file not found. Please train the model first.")
    st.stop()

@st.cache_resource
def load_model_artifact():
    return joblib.load(MODEL_FILE)


try:
    data = load_model_artifact()

    X_test = data["X_test"]
    y_test = pd.Series(data["y_test"]).reset_index(drop=True)

    model = data["models"]["Random Forest"]

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

# ==========================================
# 4. PREPARE DASHBOARD DATA
# ==========================================

results = X_test.copy().reset_index(drop=True)

results["Actual"] = y_test
results["Predicted"] = predictions

results["Risk Score"] = (
    probabilities * 100
).round(2)

results["Risk Level"] = results["Risk Score"].apply(
    lambda x: "High Risk" if x >= 70
    else "Medium Risk" if x >= 30
    else "Low Risk"
)

results["Actual Result"] = results["Actual"].map({
    0: "Legitimate",
    1: "Fraud"
})

results["Model Prediction"] = results["Predicted"].map({
    0: "Legitimate",
    1: "Fraud"
})

results["Review Status"] = "Pending Review"

results.insert(
    0,
    "Transaction ID",
    [
        "TXN-" + str(i + 1).zfill(5)
        for i in range(len(results))
    ]
)

display_columns = [
    "Transaction ID",
    "Risk Score",
    "Risk Level",
    "Actual Result",
    "Model Prediction",
    "Review Status"
]

# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🛡️ FRAUD ANALYTICS")
st.sidebar.caption("Intelligent Financial Risk System")
st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN NAVIGATION",
    [
        "Overview",
        "Transaction Monitoring",
        "Model Performance",
        "Risk Analysis",
        "Transaction Review"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### System Information")
st.sidebar.caption("Model: Random Forest")
st.sidebar.caption("Dataset: PaySim Test Sample")
st.sidebar.caption(
    f"Transactions: {len(results):,}"
)

st.sidebar.divider()
st.sidebar.caption("Educational Project | 2026")

# ==========================================
# 6. COMMON HEADER
# ==========================================

st.title("🛡️ Financial Fraud Detection")
st.caption(
    "Intelligent Transaction Risk Analysis & Monitoring System"
)

st.divider()

# ==========================================
# 7. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.subheader("📊 System Overview")

    total = len(results)

    fraud = int(results["Actual"].sum())

    legitimate = total - fraud

    detected = int(
        (
            (results["Actual"] == 1) &
            (results["Predicted"] == 1)
        ).sum()
    )

    high = int(
        (results["Risk Level"] == "High Risk").sum()
    )

    medium = int(
        (results["Risk Level"] == "Medium Risk").sum()
    )

    low = int(
        (results["Risk Level"] == "Low Risk").sum()
    )

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Transactions",
        f"{total:,}"
    )

    c2.metric(
        "Actual Fraud",
        f"{fraud:,}"
    )

    c3.metric(
        "Fraud Detected",
        f"{detected:,}"
    )

    c4.metric(
        "High Risk",
        f"{high:,}"
    )

    st.divider()

    # CHARTS

    left, right = st.columns(2)

    with left:

        st.subheader("Transaction Risk Distribution")

        risk = pd.DataFrame({
            "Risk Level": [
                "Low Risk",
                "Medium Risk",
                "High Risk"
            ],
            "Transactions": [
                low,
                medium,
                high
            ]
        })

        fig = px.pie(
            risk,
            names="Risk Level",
            values="Transactions",
            hole=0.60,
            color="Risk Level",
            color_discrete_map={
                "Low Risk": "#16a34a",
                "Medium Risk": "#f59e0b",
                "High Risk": "#ef4444"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            margin=dict(t=25, b=20, l=20, r=20)
        )

        st.plotly_chart(
            fig,
            width="stretch",
            alt="Transaction count by low, medium, and high risk level"
        )

    with right:

        st.subheader("Actual vs Predicted")

        comparison = pd.DataFrame({
            "Category": [
                "Legitimate",
                "Fraud"
            ],
            "Actual": [
                legitimate,
                fraud
            ],
            "Predicted": [
                int((results["Predicted"] == 0).sum()),
                int((results["Predicted"] == 1).sum())
            ]
        })

        fig = px.bar(
            comparison,
            x="Category",
            y=["Actual", "Predicted"],
            barmode="group",
            color_discrete_sequence=[
                "#38bdf8",
                "#f97316"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            margin=dict(t=25, b=20)
        )

        st.plotly_chart(
            fig,
            width="stretch",
            alt="Comparison of actual and predicted legitimate and fraudulent transactions"
        )

    # RECENT FLAGGED RECORDS

    st.subheader("🚨 Recent Flagged Transactions")

    flagged = results[
        results["Predicted"] == 1
    ]

    st.dataframe(
        flagged[display_columns].head(10),
        width="stretch",
        hide_index=True,
        alt="Ten flagged transactions with risk and review status",
        column_config={
            "Risk Score": st.column_config.ProgressColumn(
                "Risk Score",
                min_value=0,
                max_value=100,
                format="%.2f"
            )
        }
    )

# ==========================================
# 8. TRANSACTION MONITORING
# ==========================================

elif page == "Transaction Monitoring":

    st.subheader("📊 Transaction Monitoring")

    col1, col2 = st.columns(2)

    with col1:

        risk_filter = st.multiselect(
            "Filter by Risk Level",
            [
                "Low Risk",
                "Medium Risk",
                "High Risk"
            ],
            default=[
                "Low Risk",
                "Medium Risk",
                "High Risk"
            ]
        )

    with col2:

        limit = st.selectbox(
            "Records to Display",
            [100, 200, 500, 1000, "All"]
        )

    search = st.text_input(
        "🔍 Search Transaction ID"
    )

    filtered = results[
        results["Risk Level"].isin(risk_filter)
    ]

    if search:

        filtered = filtered[
            filtered["Transaction ID"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    st.divider()

    st.metric(
        "Matching Transactions",
        f"{len(filtered):,}"
    )

    if limit == "All":
        display_data = filtered
    else:
        display_data = filtered.head(limit)

    st.dataframe(
        display_data[display_columns],
        width="stretch",
        height=420,
        hide_index=True,
        alt="Filtered transactions with fraud risk scores",
        column_config={
            "Risk Score": st.column_config.ProgressColumn(
                "Risk Score",
                min_value=0,
                max_value=100,
                format="%.2f"
            )
        }
    )

    st.download_button(
        "⬇️ Download Transaction CSV",
        filtered.to_csv(index=False),
        "transaction_monitoring.csv",
        "text/csv"
    )

# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.subheader("🤖 Random Forest Model Performance")

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Precision", f"{precision:.2%}")
    c2.metric("Recall", f"{recall:.2%}")
    c3.metric("F1 Score", f"{f1:.2%}")
    c4.metric("PR-AUC", f"{pr_auc:.4f}")

    st.divider()

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig = px.imshow(
        cm,
        text_auto=True,
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Transactions"
        },
        x=["Legitimate", "Fraud"],
        y=["Legitimate", "Fraud"],
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        alt="Confusion matrix for legitimate and fraudulent predictions"
    )

    st.info(
        "Model metrics are calculated on the held-out test sample. "
        "Results require further validation before real-world use."
    )

# ==========================================
# 10. RISK ANALYSIS
# ==========================================

elif page == "Risk Analysis":

    st.subheader("📈 Transaction Risk Analytics")

    st.markdown("### Fraud Risk Score Distribution")

    fig = px.histogram(
        results,
        x="Risk Score",
        color="Risk Level",
        nbins=30,
        color_discrete_map={
            "Low Risk": "#16a34a",
            "Medium Risk": "#f59e0b",
            "High Risk": "#ef4444"
        }
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        alt="Distribution of transaction fraud risk scores"
    )

    st.divider()

    st.subheader("Transactions by Risk Category")

    risk = results["Risk Level"].value_counts().reset_index()

    risk.columns = [
        "Risk Level",
        "Count"
    ]

    fig = px.bar(
        risk,
        x="Risk Level",
        y="Count",
        color="Risk Level",
        color_discrete_map={
            "Low Risk": "#16a34a",
            "Medium Risk": "#f59e0b",
            "High Risk": "#ef4444"
        }
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        alt="Count of transactions in low, medium, and high risk categories"
    )

    st.divider()

    st.subheader("Top Model Indicators")

    importance = pd.DataFrame({
        "Feature": data["feature_names"],
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    ).head(10)

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 10 Fraud Detection Indicators"
    )

    fig.update_layout(
        template="plotly_dark",
        yaxis={
            "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig,
        width="stretch",
        alt="Top ten features ranked by Random Forest importance"
    )

    st.caption(
        "Feature importance indicates model contribution, "
        "not proof of a causal relationship."
    )

# ==========================================
# 11. TRANSACTION REVIEW
# ==========================================

elif page == "Transaction Review":

    st.subheader("🔍 Flagged Transaction Review")

    flagged = results[
        results["Predicted"] == 1
    ].copy()

    high_flagged = flagged[
        flagged["Risk Level"] == "High Risk"
    ]

    medium_flagged = flagged[
        flagged["Risk Level"] == "Medium Risk"
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Flagged",
        f"{len(flagged):,}"
    )

    c2.metric(
        "High Risk",
        f"{len(high_flagged):,}"
    )

    c3.metric(
        "Medium Risk",
        f"{len(medium_flagged):,}"
    )

    st.divider()

    review_filter = st.selectbox(
        "Select Review Category",
        [
            "All Flagged Transactions",
            "High Risk Only",
            "Medium Risk Only"
        ]
    )

    if review_filter == "High Risk Only":
        review_data = high_flagged

    elif review_filter == "Medium Risk Only":
        review_data = medium_flagged

    else:
        review_data = flagged

    st.dataframe(
        review_data[display_columns],
        width="stretch",
        height=420,
        hide_index=True,
        alt="Transactions selected for fraud review",
        column_config={
            "Risk Score": st.column_config.ProgressColumn(
                "Risk Score",
                min_value=0,
                max_value=100,
                format="%.2f"
            )
        }
    )

    st.download_button(
        "⬇️ Download Fraud Review Report",
        review_data.to_csv(index=False),
        "fraud_review_report.csv",
        "text/csv"
    )

# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Intelligent Financial Fraud Detection & Transaction Risk "
    "Analysis System | Educational Project"
)

st.caption(
    "Fraud alerts require human review. "
    "A model prediction is not proof of fraud."
)