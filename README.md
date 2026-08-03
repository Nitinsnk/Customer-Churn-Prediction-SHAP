[README.md](https://github.com/user-attachments/files/30647890/README.md)
# Customer Churn Prediction & Retention Dashboard

An end-to-end data science project that predicts which telecom customers are likely to churn, explains *why* using SHAP, and surfaces the results in a live, interactive dashboard for a retention team to act on.

**Live Dashboard:** [customer-churn-shap.streamlit.app](https://customer-churn-shap.streamlit.app)

---

## Problem Statement

Customer churn — when a subscriber cancels their service — is one of the most expensive problems for subscription-based businesses, since acquiring a new customer costs far more than retaining an existing one. This project builds a full pipeline to:

1. Understand *what* drives churn using SQL-based analysis
2. Predict *which* customers are at risk using a classification model
3. Explain *why* each customer is at risk using SHAP (explainable AI)
4. Present the results in a dashboard a non-technical retention team could actually use

---

## Dataset

**Source:** [IBM's official Telco Customer Churn sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d) — a widely used industry-benchmark dataset covering 7,043 customers with demographic info, account details, subscribed services, and churn status.

---

## Approach

### 1. SQL Analysis
Loaded the dataset into a SQLite database and queried it directly (rather than working off a raw CSV) to surface key churn patterns:

| Finding | Result |
|---|---|
| Churn by contract type | Month-to-month: **42.71%** vs. Two-year: **2.83%** |
| Churn by tenure | 0–6 months: **52.94%** vs. 24+ months: **14.04%** |
| Churn by payment method | Electronic check: **45.29%** vs. Automatic payments: ~15–17% |
| Avg. monthly charges | Churned customers pay **$74.44/mo** vs. **$61.27/mo** for retained customers |

*(See `load_data.py` for the full SQL queries.)*

### 2. Data Cleaning & Feature Engineering
- Converted `TotalCharges` to numeric and handled 11 missing values
- One-hot encoded categorical features
- Final modeling dataset: 7,043 rows × 31 features

### 3. Model Training
Trained and compared two classifiers on an 80/20 train-test split:

| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.8425 |
| **Random Forest** | 0.8265 |

**Random Forest was selected for the explainability stage** despite a slightly lower ROC-AUC, because `shap.TreeExplainer` integrates natively and efficiently with tree-based models, and its feature importances are more intuitive to communicate to non-technical stakeholders — the core goal of this project.

*(See `train_model.py`.)*

### 4. Explainability with SHAP
Used SHAP (SHapley Additive exPlanations) to move beyond "this customer will churn" to "this customer will churn *because of X, Y, Z*" — critical for a retention team to know how to intervene.

**Global feature importance** — what drives churn across all customers:

![SHAP Summary Plot](shap_summary_plot.png)

Tenure, fiber optic internet service, contract length, and payment method emerged as the strongest churn predictors — consistent with the SQL findings above.

**Individual customer explanation** — for the highest-risk customer in the test set (99.5% predicted churn probability):

![SHAP Force Plot](shap_customer_2927.png)

This customer's risk is driven primarily by: 1-month tenure, fiber optic service, electronic check payment, and no long-term contract — a clear, actionable profile for a retention team to target.

*(See `shap_analysis.py`.)*

### 5. Dashboard
Built and deployed an interactive Streamlit dashboard that ranks customers by predicted churn probability, with an adjustable risk threshold slider.

**Try it live:** [customer-churn-shap.streamlit.app](https://customer-churn-shap.streamlit.app)

*(See `app.py`.)*

---

## Tech Stack

- **Data & SQL:** Python, Pandas, SQLite
- **Modeling:** scikit-learn (Logistic Regression, Random Forest)
- **Explainability:** SHAP
- **Visualization & Deployment:** Matplotlib, Seaborn, Streamlit, Streamlit Community Cloud

---

## Project Structure

```
├── Telco-Customer-Churn.csv     # Raw dataset
├── load_data.py                 # SQL loading + queries + data cleaning
├── churn_model_ready.csv        # Cleaned, encoded dataset
├── train_model.py               # Model training + evaluation
├── churn_model.pkl              # Saved Random Forest model
├── X_test.csv                   # Held-out test features
├── shap_analysis.py             # SHAP explainability analysis
├── shap_summary_plot.png        # Global feature importance
├── shap_customer_2927.png       # Individual customer explanation
├── app.py                       # Streamlit dashboard
├── requirements.txt             # Dependencies
└── README.md
```

---

## What I'd Improve With More Time

- Scale numeric features and increase solver iterations to fully resolve the Logistic Regression convergence warning
- Run SHAP across the full test set rather than a 200-row sample (currently sampled for computational efficiency)
- Add a retention-action recommendation layer (e.g., suggested offer per risk driver) to the dashboard
- Set up automated retraining as new customer data comes in

---

## Author

**S. Nitin Kumar**
[GitHub](https://github.com/Nitinsnk) · [LinkedIn](http://www.linkedin.com/in/s-nitin-kumar23)
