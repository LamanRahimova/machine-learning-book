# Chapter 5: solutions to exercises 5.2-5.4 (Machine Learning, Laman Rahimova)

# %% ex_setup
import warnings, time
warnings.filterwarnings("ignore")
import pandas as pd
from pycaret.regression import (setup, create_model, tune_model,
                                predict_model, pull, get_config)
pd.set_option("display.width", 88)
df = pd.read_csv("data/insurance_charges.csv")
s = setup(data=df, target="charges", train_size=0.8, session_id=42, verbose=False)

# %% ex51
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
actual = np.array([11_000, 12_500, 26_000])
predicted = np.array([10_000, 12_000, 30_000])
mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
print(f"MAE  = {mae:,.2f}")
print(f"RMSE = {rmse:,.2f}")

# %% ex52
lr = create_model("lr", verbose=False)
predict_model(lr, verbose=False)
print(pull()[["Model", "MAE", "RMSE", "R2"]].to_string(index=False))

# %% ex53
df2 = df.copy()
df2["smoker_obese"] = ((df2["smoker"] == "yes") & (df2["bmi"] >= 30)).astype(int)
s2 = setup(data=df2, target="charges", train_size=0.8, session_id=42, verbose=False)
lr2 = create_model("lr", verbose=False)
print(pull().loc[["Mean"], ["MAE", "RMSE", "R2"]])

# %% ex54
s = setup(data=df, target="charges", train_size=0.8, session_id=42, verbose=False)
gbr = create_model("gbr", verbose=False)
t0 = time.time()
tuned = tune_model(gbr, optimize="MAE", n_iter=100, verbose=False)
print(pull().loc[["Mean"], ["MAE", "RMSE", "R2"]])
print(tuned)
print(f"Search time: {time.time() - t0:.0f} seconds")

# %% ex55
names = get_config("X_train_transformed").columns
importance = (pd.Series(gbr.feature_importances_, index=names)
                .sort_values(ascending=False).round(3))
print(importance)
print()
print(df.groupby(["smoker", df["bmi"] >= 30])["charges"].mean().round(0))
