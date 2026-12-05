# Loan Default Risk Checker: Streamlit app for Chapter 11 (solution to Exercise 11.3)
# Book: "Machine Learning" by Laman Rahimova
# Run locally from the companion folder:  streamlit run apps/solutions/loan_app_ex113.py
from pathlib import Path

import pandas as pd
import streamlit as st
from pycaret.classification import load_model, predict_model

APP_DIR = Path(__file__).parent.parent   # the apps folder
MODEL_PATH = APP_DIR / "models" / "loan_default_model"

st.set_page_config(page_title="Loan Default Risk Checker", page_icon="🏦",
                   layout="wide")


@st.cache_resource
def get_model():
    return load_model(str(MODEL_PATH), verbose=False)


model = get_model()

# ----- Sidebar: applicant data and decision threshold -----
st.sidebar.header("Applicant")
age = st.sidebar.slider("Age", 21, 69, 35)
income = st.sidebar.number_input("Annual income (USD)", 10_000, 200_000,
                                 45_000, step=1_000)
employment_years = st.sidebar.number_input("Years in current job", 0.0, 30.0,
                                           5.0, step=0.5)
loan_amount = st.sidebar.number_input("Loan amount (USD)", 1_000, 120_000,
                                      20_000, step=500)
term_months = st.sidebar.selectbox("Term (months)", [12, 24, 36, 48, 60],
                                   index=2)
debt_to_income = st.sidebar.slider("Debt-to-income ratio", 0.0, 1.0, 0.35,
                                   step=0.01)
credit_score = st.sidebar.slider("Credit score", 300, 850, 680)
late_payments_2y = st.sidebar.number_input("Late payments (last 2 years)",
                                           0, 10, 0)
home_ownership = st.sidebar.selectbox("Home ownership",
                                      ["rent", "mortgage", "own"])
purpose = st.sidebar.selectbox("Purpose", ["debt_consolidation", "car",
                                           "home_improvement", "education",
                                           "business"])

st.sidebar.header("Policy")
threshold = st.sidebar.slider("Refer to an analyst if the default "
                              "probability is at least", 0.05, 0.50, 0.15,
                              step=0.01)

# ----- Main area: prediction and decision -----
st.title("Loan Default Risk Checker")
st.write("The logistic regression model from Chapter 6 estimates the "
         "probability that an applicant will default. Synthetic data.")

applicant = pd.DataFrame([{
    "age": age, "income": float(income),
    "employment_years": employment_years, "loan_amount": float(loan_amount),
    "term_months": term_months, "debt_to_income": debt_to_income,
    "credit_score": credit_score, "late_payments_2y": late_payments_2y,
    "home_ownership": home_ownership, "purpose": purpose}])

result = predict_model(model, data=applicant, raw_score=True, verbose=False)
p_default = float(result["prediction_score_1"].iloc[0])

col1, col2, col3 = st.columns(3)
col1.metric("Default probability", f"{p_default:.1%}")
col2.metric("Threshold", f"{threshold:.0%}")
col3.metric("Loan-to-income", f"{loan_amount / income:.2f}")

if p_default >= threshold:
    st.error("Decision: REFER to a credit analyst. The default probability "
             "is at or above the threshold.")
else:
    st.success("Decision: APPROVE. The default probability is below the "
               "threshold.")

st.progress(min(p_default, 1.0))
with st.expander("How to read this result"):
    st.write(
        "The threshold of 15% comes from the cost analysis in Chapter 6: "
        "a missed default costs much more than a wrongly referred "
        "applicant, so the threshold is far below 50%. The model supports "
        "the decision; a person makes the final decision.")

# ----- Exercise 11.3: score a file of applicants -----
st.divider()
st.subheader("Score a file of applicants")
file = st.file_uploader("Upload a CSV file with the same columns as "
                        "loan_default.csv (the default column is optional)",
                        type="csv")
if file is not None:
    batch = pd.read_csv(file).drop(columns=["default"], errors="ignore")
    scores = predict_model(model, data=batch, raw_score=True,
                           verbose=False)["prediction_score_1"]
    batch["p_default"] = scores.round(3)
    batch["decision"] = (scores >= threshold).map({True: "REFER",
                                                   False: "APPROVE"})
    st.write(batch["decision"].value_counts())
    st.dataframe(batch[["age", "income", "loan_amount", "credit_score",
                        "late_payments_2y", "p_default", "decision"]],
                 hide_index=True)
    st.download_button("Download decisions", batch.to_csv(index=False),
                       "loan_decisions.csv", "text/csv")
