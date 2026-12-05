# Insurance Charges Estimator: Streamlit app for Chapter 11 (solution to Exercise 11.1)
# Book: "Machine Learning" by Laman Rahimova
# Run locally from the companion folder:  streamlit run apps/solutions/insurance_app_ex111.py
from pathlib import Path

import pandas as pd
import streamlit as st
from pycaret.regression import load_model, predict_model

APP_DIR = Path(__file__).parent.parent   # the apps folder
MODEL_PATH = APP_DIR / "models" / "insurance_charges_model"

st.set_page_config(page_title="Insurance Charges Estimator", page_icon="💲")


@st.cache_resource                      # load the model only once
def get_model():
    return load_model(str(MODEL_PATH), verbose=False)


model = get_model()

st.title("Insurance Charges Estimator")
st.write("Estimate the annual health-insurance charges of a customer. "
         "The model was trained in Chapter 5 on synthetic data.")

with st.form("customer"):
    col1, col2 = st.columns(2)
    age = col1.slider("Age", 18, 64, 40)
    bmi = col2.number_input("Body mass index (BMI)", 15.0, 50.0, 28.0,
                            step=0.1)
    children = col1.selectbox("Children", [0, 1, 2, 3, 4, 5])
    smoker = col2.radio("Smoker", ["no", "yes"], horizontal=True)
    sex = col1.radio("Sex", ["female", "male"], horizontal=True)
    region = col2.selectbox("Region", ["east", "north", "south", "west"])
    submitted = st.form_submit_button("Estimate charges")

if submitted:
    customer = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi,
                              "children": children, "smoker": smoker,
                              "region": region}])
    result = predict_model(model, data=customer, verbose=False)
    charges = float(result["prediction_label"].iloc[0])
    st.metric("Estimated annual charges", f"USD {charges:,.0f}")
    st.caption("This is an estimate from a machine learning model, "
               "not an insurance quote.")

st.divider()
st.subheader("Score a file")
file = st.file_uploader("Upload a CSV file with the columns age, sex, bmi, "
                        "children, smoker, region", type="csv")
if file is not None:
    batch = pd.read_csv(file)
    result = predict_model(model, data=batch, verbose=False)
    scored = batch.copy()               # keep the original values
    scored["estimated_charges"] = result["prediction_label"].round(2)
    st.dataframe(scored, hide_index=True)
    st.download_button("Download results", scored.to_csv(index=False),
                       "estimated_charges.csv", "text/csv")

# ----- Exercise 11.1: what-if chart for BMI and smoking -----
if submitted:
    st.subheader("What if the BMI were different?")
    grid = pd.DataFrame([{"age": age, "sex": sex, "bmi": b,
                          "children": children, "smoker": s,
                          "region": region}
                         for s in ["no", "yes"]
                         for b in range(18, 46)])
    grid["charges"] = predict_model(model, data=grid,
                                    verbose=False)["prediction_label"]
    chart = grid.pivot(index="bmi", columns="smoker", values="charges")
    chart.columns = ["non-smoker", "smoker"]
    st.line_chart(chart, x_label="BMI", y_label="Estimated charges (USD)")
