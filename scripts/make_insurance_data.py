"""Generate the synthetic health-insurance charges dataset used in Chapter 5.
SYNTHETIC DATA: created for the book "Machine Learning" by Laman Rahimova.
No real person is described. Run: python make_insurance_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
n = 1500
age = rng.integers(18, 65, n)
sex = rng.choice(["female", "male"], n)
bmi = np.clip(rng.normal(29.5, 5.8, n), 16, 52).round(1)
children = np.clip(rng.poisson(1.1, n), 0, 5)
smoker = rng.choice(["yes", "no"], n, p=[0.21, 0.79])
region = rng.choice(["north", "south", "east", "west"], n)

is_smoker = smoker == "yes"
charges = (
    1800
    + 255 * age
    + 330 * np.maximum(bmi - 25, 0)
    + 480 * children
    + 21000 * is_smoker
    + 16000 * (is_smoker & (bmi >= 30))
    + np.where(region == "east", 650, 0)
)
charges = charges * rng.lognormal(0, 0.12, n)          # multiplicative noise
charges += rng.choice([0, 1], n, p=[0.94, 0.06]) * rng.uniform(5000, 25000, n)  # rare large claims
df = pd.DataFrame({"age": age, "sex": sex, "bmi": bmi, "children": children,
                   "smoker": smoker, "region": region, "charges": charges.round(2)})
df.to_csv("insurance_charges.csv", index=False)
print(df.shape)
print(df.head())
