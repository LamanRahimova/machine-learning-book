# Chapter 10: solutions to the exercises (Machine Learning, Laman Rahimova)

# %% ex_setup
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from pycaret.time_series import (setup, create_model, tune_model,
                                 blend_models, finalize_model,
                                 predict_model, pull)
pd.set_option("display.width", 88)
df = pd.read_csv("data/electricity_demand.csv")
y = df.set_index(pd.PeriodIndex(df["month"], freq="M"))["demand_gwh"]
s = setup(data=y, fh=12, fold=3, session_id=42, verbose=False)

# %% ex101
for model_id in ["naive", "snaive"]:
    create_model(model_id, verbose=False)
    m = pull().loc["Mean"]
    print(f"{model_id:7s} CV MASE={m['MASE']:.4f}  MAPE={m['MAPE']:.4f}")
tuned = tune_model(create_model("ets", verbose=False), verbose=False)
m = pull().loc["Mean"]
print(f"{'ets':7s} CV MASE={m['MASE']:.4f}  MAPE={m['MAPE']:.4f}")

# %% ex102
final = finalize_model(tuned)
fc = predict_model(final, fh=12, return_pred_int=True, coverage=0.9)
fc["width"] = fc["upper"] - fc["lower"]
print(fc.round(1))
peak = fc["upper"].max()
print(f"\nPlan capacity for a peak of about {peak:,.0f} GWh "
      f"(upper 90% bound, month {fc['upper'].idxmax()})")

# %% ex103
models = [create_model(m, verbose=False)
          for m in ["rf_cds_dt", "lr_cds_dt", "auto_arima"]]
blend = blend_models(models, method="mean", verbose=False)
print("Blend CV:", pull().loc[["Mean"], ["MASE", "MAE", "MAPE"]]
      .to_string(header=False))
for name, model in [("tuned ETS", tuned), ("blend", blend)]:
    predict_model(model, verbose=False)
    h = pull().iloc[0]
    print(f"{name:10s} holdout MASE={h['MASE']:.4f}  MAE={h['MAE']:.2f}")
