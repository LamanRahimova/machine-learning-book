# Chapter 10: Time Series Forecasting with PyCaret
# Book: "Machine Learning" by Laman Rahimova
# Run from the companion folder:  python code/ch10_time_series.py

# %% imports
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from pycaret.time_series import (setup, check_stats, compare_models,
                                 create_model, tune_model, plot_model,
                                 finalize_model, predict_model,
                                 save_model, load_model, pull)

pd.set_option("display.width", 100)
pd.set_option("display.max_columns", 12)

# %% load
df = pd.read_csv("data/electricity_demand.csv")
print(df.head(3))
print(df.tail(3))

# %% to_series
y = df.set_index(pd.PeriodIndex(df["month"], freq="M"))["demand_gwh"]
print(y.index.min(), "to", y.index.max(), "|", len(y), "months")
print(y.describe().round(1))

# %% yearly
yearly = y.groupby(y.index.year).agg(["mean", "min", "max"]).round(0)
print(yearly.head(4))
print("...")
print(yearly.tail(3))

# %% by_month
print(y.groupby(y.index.month).mean().round(0).to_frame("avg_gwh").T.to_string())

# %% setup
s = setup(data=y, fh=12, fold=3, session_id=42, verbose=False)
print(pull().iloc[:16].to_string(index=False))

# %% plot_ts
plot_model(plot="ts")

# %% plot_decomp
plot_model(plot="decomp")

# %% stats
stats = check_stats()
cols = ["Test", "Test Name", "Data", "Property", "Value"]
keep = stats["Test"].isin(["White Noise", "Stationarity", "Normality"])
print(stats.loc[keep & (stats["Data"] == "Transformed"), cols]
      .to_string(index=False))

# %% compare
best = compare_models(include=["naive", "snaive", "polytrend", "arima",
                               "auto_arima", "exp_smooth", "ets", "theta",
                               "lr_cds_dt", "rf_cds_dt"],
                      sort="MASE", verbose=False)
print(pull()[["Model", "MASE", "MAE", "RMSE", "MAPE"]].to_string())
print("\nBest model:", best)

# %% create
ets = create_model("ets", verbose=False)
print(ets)
print(pull()[["cutoff", "MASE", "MAE", "RMSE", "MAPE"]])

# %% tune
tuned = tune_model(ets, verbose=False)
print(pull().loc[["Mean", "SD"], ["MASE", "MAE", "RMSE", "MAPE"]])
print(tuned)

# %% holdout
pred = predict_model(tuned, verbose=False)
print(pull()[["Model", "MASE", "MAE", "RMSE", "MAPE"]]
      .to_string(index=False))

# %% plot_forecast
plot_model(tuned, plot="forecast")

# %% finalize
final = finalize_model(tuned)
future = predict_model(final, fh=12)
print(future.round(1))

# %% plot_future
plot_model(final, plot="forecast", data_kwargs={"fh": 24})

# %% save
save_model(final, "models/electricity_forecast_model")
loaded = load_model("models/electricity_forecast_model")
print(predict_model(loaded, fh=3).round(1))
