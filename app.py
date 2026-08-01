import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Risk Dashboard", layout="wide")
st.title("📉 Customer Churn Prediction Dashboard")
st.write("Identify at-risk customers and the key factors driving their churn risk.")

model = joblib.load("churn_model.pkl")
X_test = pd.read_csv("X_test.csv")

X_test['churn_probability'] = model.predict_proba(X_test)[:, 1]

st.sidebar.header("Filter")
min_prob = st.sidebar.slider("Minimum churn probability", 0.0, 1.0, 0.5, 0.05)

filtered = X_test[X_test['churn_probability'] >= min_prob].sort_values(
    'churn_probability', ascending=False
)

st.subheader(f"At-risk customers (probability ≥ {min_prob})")
st.write(f"Showing {len(filtered)} customers")
st.dataframe(filtered[['tenure', 'MonthlyCharges', 'TotalCharges', 'churn_probability']].head(50))

st.subheader("Key churn drivers (from analysis)")
st.markdown("""
- **Tenure**: Newer customers (low tenure) churn far more often
- **Contract type**: Month-to-month customers churn at 42.7% vs. 2.8% for two-year contracts
- **Payment method**: Electronic check users churn at 45.3%, nearly 3x automatic payment methods
- **Internet service**: Fiber optic customers show higher churn risk
""")
