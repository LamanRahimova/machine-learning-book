"""Synthetic retail customer dataset for Chapter 7 (clustering): RFM-style features.
SYNTHETIC DATA created for "Machine Learning" by Laman Rahimova."""
import numpy as np, pandas as pd
rng = np.random.default_rng(707)
groups = {  # name: (n, recency days mean, orders/yr mean, avg basket USD mean)
    "loyal": (250, 12, 30, 65), "big_spenders": (150, 25, 10, 240),
    "occasional": (350, 70, 5, 45), "lapsed": (250, 210, 2, 55)}
rows = []
for g, (n, r, f, m) in groups.items():
    rows.append(pd.DataFrame({
        "recency_days": np.clip(rng.normal(r, r * 0.35, n), 1, 365).round(),
        "orders_per_year": np.clip(rng.normal(f, f * 0.3, n), 1, None).round(),
        "avg_basket_usd": np.clip(rng.normal(m, m * 0.25, n), 5, None).round(2),
        "online_share": np.clip(rng.beta(2, 2, n) + (0.25 if g == "loyal" else 0), 0, 1).round(2)}))
df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)
df.insert(0, "customer_id", [f"C{i:05d}" for i in range(1, len(df) + 1)])
df.to_csv("retail_customers.csv", index=False)   # true group is NOT saved: clustering is unsupervised
print(df.shape); print(df.describe().round(1))
