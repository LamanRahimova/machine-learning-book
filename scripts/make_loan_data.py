"""Synthetic loan-default dataset for Chapter 6 (classification).
SYNTHETIC DATA created for "Machine Learning" by Laman Rahimova. No real person is described."""
import numpy as np, pandas as pd
rng = np.random.default_rng(606)
n = 3000
age = rng.integers(21, 70, n)
income = np.round(rng.lognormal(10.6, 0.45, n), -2)              # annual income, USD
employment_years = np.clip(rng.gamma(2.0, 3.0, n), 0, 40).round(1)
loan_amount = np.round(income * rng.uniform(0.1, 0.9, n), -2)
term_months = rng.choice([12, 24, 36, 48, 60], n, p=[.1, .2, .35, .15, .2])
debt_to_income = np.clip(rng.beta(2.2, 5, n) + loan_amount / income * 0.15, 0, 1).round(3)
credit_score = np.clip(rng.normal(680, 70, n), 300, 850).round()
late_payments_2y = rng.poisson(np.clip((720 - credit_score) / 60, 0.05, None))
home = rng.choice(["rent", "mortgage", "own"], n, p=[.45, .4, .15])
purpose = rng.choice(["car", "home_improvement", "debt_consolidation", "business", "education"], n)
z = (-2.05 - 0.012 * (credit_score - 680) + 2.6 * (debt_to_income - 0.3) + 0.35 * late_payments_2y
     - 0.04 * employment_years + 0.012 * (term_months - 36) + 0.35 * (home == "rent")
     + 0.4 * (purpose == "business") - 0.000004 * (income - 40000))
p = 1 / (1 + np.exp(-z))
default = (rng.uniform(size=n) < p).astype(int)
df = pd.DataFrame(dict(age=age, income=income, employment_years=employment_years, loan_amount=loan_amount,
    term_months=term_months, debt_to_income=debt_to_income, credit_score=credit_score.astype(int),
    late_payments_2y=late_payments_2y, home_ownership=home, purpose=purpose, default=default))
df.to_csv("loan_default.csv", index=False)
print(df.shape, "default rate:", round(df.default.mean(), 3))
