# Chapter 7: solutions to the exercises (Machine Learning, Laman Rahimova)

# %% ex_setup
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pycaret.clustering import setup, create_model, assign_model, pull
pd.set_option("display.width", 88)
pd.set_option("display.max_columns", 12)
customers = pd.read_csv("data/retail_customers.csv")
features = ["recency_days", "orders_per_year", "avg_basket_usd",
            "online_share"]

def profile(result):
    result[features] = result[features].astype(float)
    p = result.groupby("Cluster")[features].mean().round(1)
    p["customers"] = result["Cluster"].value_counts().sort_index()
    return p

# %% ex71
setup(data=customers, ignore_features=["customer_id"], normalize=False,
      session_id=42, verbose=False)
km_raw = create_model("kmeans", num_clusters=4, verbose=False)
print("Silhouette:", pull()["Silhouette"].iloc[0])
print(profile(assign_model(km_raw)))

# %% ex72
setup(data=customers, ignore_features=["customer_id"], normalize=True,
      session_id=42, verbose=False)
km5 = create_model("kmeans", num_clusters=5, verbose=False)
print("Silhouette:", pull()["Silhouette"].iloc[0])
print(profile(assign_model(km5)))

# %% ex73
# Re-create the data exactly as in the chapter, but keep the group name
rng = np.random.default_rng(707)
groups = {"loyal": (250, 12, 30, 65), "big_spenders": (150, 25, 10, 240),
          "occasional": (350, 70, 5, 45), "lapsed": (250, 210, 2, 55)}
parts = []
for name, (n, r, f, m) in groups.items():
    parts.append(pd.DataFrame({
        "recency_days": np.clip(rng.normal(r, r * 0.35, n), 1, 365).round(),
        "orders_per_year": np.clip(rng.normal(f, f * 0.3, n), 1, None).round(),
        "avg_basket_usd": np.clip(rng.normal(m, m * 0.25, n), 5, None).round(2),
        "online_share": np.clip(rng.beta(2, 2, n)
                                + (0.25 if name == "loyal" else 0), 0, 1).round(2),
        "true_group": name,
    }))
truth = (pd.concat(parts, ignore_index=True)
           .sample(frac=1, random_state=7).reset_index(drop=True))
setup(data=truth, ignore_features=["true_group"], normalize=True,
      session_id=42, verbose=False)
km = create_model("kmeans", num_clusters=4, verbose=False)
result = assign_model(km)
print(pd.crosstab(truth["true_group"], result["Cluster"]))
