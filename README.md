# Financial Fraud Detection and Risk Analytics

An end-to-end fraud detection project that trains machine learning models on transaction data and presents held-out test results through an interactive Streamlit dashboard.

## Features

- Logistic Regression and Random Forest model training
- Engineered balance and transaction features
- Precision, recall, F1 score, PR-AUC, and confusion matrix
- Risk classification: Low, Medium, and High
- Transaction monitoring, filtering, CSV exports, and review views
- Random Forest feature importance

## Project structure

```text
fraud_risk_analytics/
├── app.py                  # Streamlit dashboard
├── data/
│   ├── transactions.csv
│   └── fraudguard.db
├── database/
│   └── db_manager.py
├── dashboard/
│   └── visualizations.py
├── models/
│   └── fraud_model.joblib
├── reports/
│   └── report_generator.py
└── src/
    ├── data_loader.py
    ├── evaluate_model.py
    ├── explainability.py
    ├── feature_engineering.py
    ├── preprocessing.py
    ├── risk_scoring.py
    └── train_model.py
```

## Setup

### 1. Create a virtual environment

```powershell
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Train the models

```powershell
python src\train_model.py
```

### 3. Evaluate the models

```powershell
python src\evaluate_model.py
python reports\report_generator.py
```

### 4. Run the dashboard

```powershell
streamlit run app.py
```

Open `http://localhost:8501`.

## Current model result

The saved test split contains 25,600 transactions, including 36 fraudulent transactions. The current Random Forest model reports:

| Metric | Result |
|---|---:|
| Precision | 100.00% |
| Recall | 94.44% |
| F1 score | 97.14% |
| PR-AUC | 0.9992 |

The confusion matrix is:

|  | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 25,564 | 0 |
| Actual Fraud | 2 | 34 |

## Submission files

Submit the project folder or a ZIP archive containing:

- Source code and trained model
- Dataset or dataset acquisition details
- README setup instructions
- Project report
- Screenshots of the dashboard
- Evaluation report

## Responsible use

This project is for educational analysis. A model prediction is a risk signal, not proof of fraud. Production use requires human review, threshold tuning, bias and drift analysis, and additional validation on unseen real-world data.