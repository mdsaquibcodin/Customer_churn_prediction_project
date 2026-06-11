import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -------------------------
# Load Model
# -------------------------
model = joblib.load("best_churn_pipeline.pkl")

# -------------------------
# Custom CSS
# -------------------------
st.markdown("""
<style>
.main {
    padding: 2rem;
}

.stButton > button {
    width: 100%;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
}

.pred-box {
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# Title
# -------------------------
st.title("🏦 Bank Customer Churn Prediction")
st.markdown(
    "Predict whether a customer is likely to leave the bank."
)

# -------------------------
# Input Section
# -------------------------
st.header("Customer Information")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=650
    )

    country = st.selectbox(
        "Country",
        ["France", "Germany", "Spain"]
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    age = st.slider(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    tenure = st.slider(
        "Tenure",
        min_value=0,
        max_value=10,
        value=5
    )

with col2:
    balance = st.number_input(
        "Balance",
        min_value=0.0,
        max_value=300000.0,
        value=50000.0
    )

    products_number = st.selectbox(
        "Number of Products",
        [1, 2, 3, 4]
    )

    credit_card = st.selectbox(
        "Has Credit Card",
        [0, 1]
    )

    active_member = st.selectbox(
        "Is Active Member",
        [0, 1]
    )

    estimated_salary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        max_value=300000.0,
        value=50000.0
    )

# -------------------------
# Prediction Button
# -------------------------
if st.button("🚀 Predict Churn"):

    # Original features
    input_df = pd.DataFrame({
        "credit_score": [credit_score],
        "country": [country],
        "gender": [gender],
        "age": [age],
        "tenure": [tenure],
        "balance": [balance],
        "products_number": [products_number],
        "credit_card": [credit_card],
        "active_member": [active_member],
        "estimated_salary": [estimated_salary]
    })

    # -------------------------
    # Feature Engineering
    # -------------------------

    # balance_per_product
    input_df["balance_per_product"] = (
        input_df["balance"] /
        input_df["products_number"].replace(0, np.nan)
    )
    input_df["balance_per_product"].fillna(0, inplace=True)

    # salary_balance_ratio
    input_df["salary_balance_ratio"] = (
        input_df["estimated_salary"] /
        input_df["balance"].replace(0, np.nan)
    )

    input_df["salary_balance_ratio"].replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    input_df["salary_balance_ratio"].fillna(
        input_df["salary_balance_ratio"].median(),
        inplace=True
    )

    # age_group
    age_bins = [0, 25, 35, 45, 55, 65, 100]
    age_labels = ['<25', '25-34', '35-44', '45-54', '55-64', '65+']

    input_df["age_group"] = pd.cut(
        input_df["age"],
        bins=age_bins,
        labels=age_labels
    )

    # tenure_bucket
    tenure_bins = [-1, 0, 2, 5, 10, 100]
    tenure_labels = ['0', '1-2', '3-5', '6-10', '10+']

    input_df["tenure_bucket"] = pd.cut(
        input_df["tenure"],
        bins=tenure_bins,
        labels=tenure_labels
    )

    # high_balance
    # Using same threshold as training approximation
    input_df["high_balance"] = (
        input_df["balance"] > 100000
    ).astype(int)

    try:

        prediction = model.predict(input_df)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_df)[0][1]
        else:
            probability = 0

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(
                f"⚠️ Customer is likely to churn ({probability:.2%})"
            )
        else:
            st.success(
                f"✅ Customer is likely to stay ({(1-probability):.2%})"
            )

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        st.progress(int(probability * 100))

        st.subheader("Customer Summary")
        st.dataframe(input_df)

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.caption("Built with Streamlit, Scikit-Learn and Machine Learning")