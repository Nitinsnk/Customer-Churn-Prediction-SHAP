import pandas as pd
import numpy as np
import os
import joblib
import shap
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the saved model and test data
model = joblib.load(os.path.join(BASE_DIR, "churn_model.pkl"))
X_test = pd.read_csv(os.path.join(BASE_DIR, "X_test.csv"))

# Build the SHAP explainer for our Random Forest
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# For binary classification, shap_values is a list [class_0, class_1]
# We care about class 1 = churn
if isinstance(shap_values, list):
    shap_values_churn = shap_values[1]
else:
    shap_values_churn = shap_values[:, :, 1]

# STEP 1: Global summary plot - which features matter most overall
plt.figure()
shap.summary_plot(shap_values_churn, X_test, show=False)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "shap_summary_plot.png"), dpi=150)
plt.close()
print("Saved shap_summary_plot.png")

# STEP 2: Explain a few individual at-risk customers
churn_probs = model.predict_proba(X_test)[:, 1]
X_test_with_prob = X_test.copy()
X_test_with_prob['churn_probability'] = churn_probs

top_risk_customers = X_test_with_prob.sort_values('churn_probability', ascending=False).head(3)
print("\nTop 3 highest-risk customers (by predicted churn probability):")
print(top_risk_customers[['churn_probability']])

# Save individual force plots for these customers
for idx in top_risk_customers.index:
    plt.figure()
    shap.force_plot(
        explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
        shap_values_churn[X_test.index.get_loc(idx)],
        X_test.loc[idx],
        matplotlib=True,
        show=False
    )
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, f"shap_customer_{idx}.png"), dpi=150)
    plt.close()

print("\nSaved individual SHAP force plots for top 3 at-risk customers")
print("\nDone with SHAP analysis")
