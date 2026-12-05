"""Synthetic monthly electricity demand series (GWh) for Chapter 10.
SYNTHETIC DATA created for "Machine Learning" by Laman Rahimova: trend + yearly seasonality + noise."""
import numpy as np, pandas as pd
rng = np.random.default_rng(1010)
idx = pd.period_range("2012-01", "2025-12", freq="M")
t = np.arange(len(idx))
month = idx.month.values
season = 180 * np.cos(2 * np.pi * (month - 1) / 12) + 120 * np.cos(4 * np.pi * (month - 7.5) / 12)
trend = 2400 + 4.2 * t
covid = np.where((idx >= pd.Period("2020-04", "M")) & (idx <= pd.Period("2020-07", "M")), -140, 0)
noise = rng.normal(0, 35, len(t))
y = (trend + season + covid + noise).round(1)
pd.DataFrame({"month": idx.astype(str), "demand_gwh": y}).to_csv("electricity_demand.csv", index=False)
print(len(y), y[:6])
