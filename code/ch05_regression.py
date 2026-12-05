# Chapter 5: Regression with PyCaret
# Book: "Machine Learning" by Laman Rahimova
# Run from the companion folder:  python code/ch05_regression.py
# In Jupyter or VS Code, run one "# %%" cell at a time.

# %% imports
import warnings
warnings.filterwarnings("ignore")      # hide library warnings in the book

import pandas as pd
import matplotlib.pyplot as plt
from pycaret.regression import (setup, compare_models, create_model,
                                tune_model, predict_model, plot_model,
                                finalize_model, save_model, load_model,
                                pull)

pd.set_option("display.width", 88)     # fit tables to the page
pd.set_option("display.max_columns", 12)

# %% load
df = pd.read_csv("data/insurance_charges.csv")
print(df.shape)
print(df.head())

# %% info
df.info()

# %% describe
print(df.describe().round(1))

# %% categories
for col in ["sex", "smoker", "region"]:
    print(df[col].value_counts(), "\n")

# %% hist
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(df["charges"], bins=50, color="#1F4FA3")
ax.set_xlabel("Annual charges (USD)")
ax.set_ylabel("Number of customers")
ax.set_title("Distribution of annual insurance charges")
plt.show()

# %% groups
summary = (df.groupby("smoker")["charges"]
             .agg(["count", "mean", "median"])
             .round(0))
print(summary)

# %% scatter
colors = df["smoker"].map({"no": "#1F4FA3", "yes": "#F5B700"})
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.scatter(df["bmi"], df["charges"], c=colors, s=10, alpha=0.7)
ax.axvline(30, color="#111418", linestyle="--", linewidth=1)
ax.set_xlabel("Body mass index (BMI)")
ax.set_ylabel("Annual charges (USD)")
ax.set_title("Charges by BMI (yellow = smoker, blue = non-smoker)")
plt.show()

# %% corr
print(df[["age", "bmi", "children", "charges"]].corr().round(2))

# %% setup
s = setup(data=df, target="charges", train_size=0.8,
          session_id=42, verbose=False)
info = pull()
print(info.iloc[:10].to_string(index=False))

# %% compare
best = compare_models(sort="MAE", verbose=False)
results = pull()
print(results[["Model", "MAE", "RMSE", "R2", "MAPE"]].to_string())
print("\nBest model:", best)

# %% create
gbr = create_model("gbr", verbose=False)
print(pull()[["MAE", "RMSE", "R2", "MAPE"]])

# %% tune
tuned_gbr = tune_model(gbr, optimize="MAE", n_iter=25, verbose=False)
print(pull().loc[["Mean", "Std"], ["MAE", "RMSE", "R2", "MAPE"]])
print("\n", tuned_gbr)

# %% holdout
holdout_pred = predict_model(tuned_gbr, verbose=False)
print(pull()[["Model", "MAE", "RMSE", "R2", "MAPE"]].to_string(index=False))
print()
cols = ["age", "bmi", "charges", "prediction_label"]
print(holdout_pred[cols].head().astype(float).round(1))

# %% newdata
new_customers = pd.DataFrame({
    "age":      [25, 52, 45],
    "sex":      ["female", "male", "female"],
    "bmi":      [22.5, 33.0, 28.4],
    "children": [0, 2, 1],
    "smoker":   ["no", "yes", "no"],
    "region":   ["north", "east", "south"],
})
pred = predict_model(tuned_gbr, data=new_customers, verbose=False)
print(pred[["age", "bmi", "smoker", "prediction_label"]].round(1))

# %% plot_residuals
plot_model(tuned_gbr, plot="residuals")

# %% plot_error
plot_model(tuned_gbr, plot="error")

# %% plot_feature
plot_model(tuned_gbr, plot="feature")

# %% finalize
final_gbr = finalize_model(tuned_gbr)
for step_name, step in final_gbr.steps:     # list the pipeline steps
    print(f"{step_name:22} {type(step).__name__}")

# %% save
save_model(final_gbr, "models/insurance_charges_model")

# %% load_model
loaded = load_model("models/insurance_charges_model")
check = predict_model(loaded, data=new_customers, verbose=False)
print(check[["age", "smoker", "prediction_label"]].round(1))
