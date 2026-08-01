import pandas as pd
import sqlite3
import os

# This automatically finds the folder this script is sitting in
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "Telco-Customer-Churn.csv")
db_path = os.path.join(BASE_DIR, "churn.db")

# STEP A: Load CSV and build the database
df = pd.read_csv(csv_path)
conn = sqlite3.connect(db_path)
df.to_sql("customers", conn, if_exists="replace", index=False)
print(" Database created at:", db_path)
print(" Rows loaded:", len(df))

# STEP B: Run all SQL queries immediately, same connection, same run
print("\n--- Churn Rate by Contract Type ---")
print(pd.read_sql("""
SELECT Contract, COUNT(*) AS total_customers,
       ROUND(100.0*SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END)/COUNT(*),2) AS churn_rate_pct
FROM customers GROUP BY Contract ORDER BY churn_rate_pct DESC;
""", conn))

print("\n--- Avg Charges: Churned vs Retained ---")
print(pd.read_sql("""
SELECT Churn, ROUND(AVG(MonthlyCharges),2) AS avg_monthly_charges,
       ROUND(AVG(TotalCharges),2) AS avg_total_charges
FROM customers GROUP BY Churn;
""", conn))

print("\n--- Churn Rate by Tenure Bucket ---")
print(pd.read_sql("""
SELECT CASE
    WHEN tenure<=6 THEN '0-6 months'
    WHEN tenure<=12 THEN '6-12 months'
    WHEN tenure<=24 THEN '12-24 months'
    ELSE '24+ months' END AS tenure_bucket,
    COUNT(*) AS total_customers,
    ROUND(100.0*SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END)/COUNT(*),2) AS churn_rate_pct
FROM customers GROUP BY tenure_bucket ORDER BY churn_rate_pct DESC;
""", conn))

print("\n--- Churn Rate by Payment Method ---")
print(pd.read_sql("""
SELECT PaymentMethod, COUNT(*) AS total_customers,
       ROUND(100.0*SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END)/COUNT(*),2) AS churn_rate_pct
FROM customers GROUP BY PaymentMethod ORDER BY churn_rate_pct DESC;
""", conn))

import numpy as np

# STEP C: Clean the data
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print("\nMissing values after conversion:")
print(df.isnull().sum()[df.isnull().sum() > 0])

df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Drop customerID - not useful for prediction
df_model = df.drop(columns=['customerID'])

# Encode target variable
df_model['Churn'] = df_model['Churn'].map({'Yes': 1, 'No': 0})

# One-hot encode categorical columns
categorical_cols = df_model.select_dtypes(include='object').columns.tolist()
df_model = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)

print("\nFinal shape after encoding:", df_model.shape)
print("Churn distribution:\n", df_model['Churn'].value_counts())

# Save the cleaned/encoded data for the modeling step
df_model.to_csv(os.path.join(BASE_DIR, "churn_model_ready.csv"), index=False)
print("\nSaved churn_model_ready.csv for modeling step")

conn.close()
print("\nAll done.")
