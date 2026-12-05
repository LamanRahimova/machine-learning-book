# Chapter 7: Clustering with PyCaret
# Book: "Machine Learning" by Laman Rahimova
# Run from the companion folder:  python code/ch07_clustering.py

# %% imports
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pycaret.clustering import (setup, create_model, assign_model,
                                plot_model, predict_model, save_model,
                                load_model, pull)

pd.set_option("display.width", 88)
pd.set_option("display.max_columns", 12)

# %% generate
# Synthetic retail customers. Four hidden groups with different behaviour:
# name: (customers, recency days, orders per year, average basket USD)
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
    }))
customers = (pd.concat(parts, ignore_index=True)
               .sample(frac=1, random_state=7).reset_index(drop=True))
customers.insert(0, "customer_id",
                 [f"C{i:05d}" for i in range(1, len(customers) + 1)])
customers.to_csv("data/retail_customers.csv", index=False)
print(customers.shape)
print(customers.head())

# %% describe
print(customers.describe().round(1).T)

# %% hist
features = ["recency_days", "orders_per_year", "avg_basket_usd",
            "online_share"]
fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
for ax, col in zip(axes, features):
    ax.hist(customers[col], bins=30, color="#1E8A5A")
    ax.set_title(col, fontsize=9)
plt.tight_layout()
plt.show()

# %% scatter
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.scatter(customers["orders_per_year"], customers["avg_basket_usd"],
           s=8, alpha=0.6, color="#1F4FA3")
ax.set_xlabel("Orders per year")
ax.set_ylabel("Average basket (USD)")
ax.set_title("Customers before clustering")
plt.show()

# %% setup
s = setup(data=customers, ignore_features=["customer_id"],
          normalize=True, session_id=42, verbose=False)
print(pull().iloc[:8].to_string(index=False))

# %% plot_elbow
kmeans_probe = create_model("kmeans", verbose=False)
plot_model(kmeans_probe, plot="elbow")

# %% create
kmeans = create_model("kmeans", num_clusters=4, verbose=False)
print(pull())
print(kmeans)

# %% plot_silhouette
plot_model(kmeans, plot="silhouette")

# %% assign
result = assign_model(kmeans)
result[features] = result[features].astype(float)   # float32 -> float64
print(result.head())
print()
print(result["Cluster"].value_counts().sort_index())

# %% profile
profile = (result.groupby("Cluster")[features]
                 .mean().round(1))
profile["customers"] = result["Cluster"].value_counts().sort_index()
print(profile)

# %% plot_clusters
colors = {"Cluster 0": "#1F4FA3", "Cluster 1": "#F5B700",
          "Cluster 2": "#1E8A5A", "Cluster 3": "#111418"}
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for name, part in result.groupby("Cluster"):
    ax.scatter(part["orders_per_year"], part["avg_basket_usd"], s=8,
               alpha=0.7, color=colors[name], label=name)
ax.set_xlabel("Orders per year")
ax.set_ylabel("Average basket (USD)")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Customers coloured by k-means cluster")
plt.show()

# %% compare_algos
for model_id in ["kmeans", "birch", "hclust"]:
    m = create_model(model_id, num_clusters=4, verbose=False)
    print(f"{model_id:7s}", pull()[["Silhouette", "Calinski-Harabasz",
                                    "Davies-Bouldin"]].round(3)
          .to_string(index=False, header=(model_id == "kmeans")))

# %% save
save_model(kmeans, "models/customer_segments_model")

# %% newdata
loaded = load_model("models/customer_segments_model")
new_customers = pd.DataFrame({
    "customer_id": ["N001", "N002"],
    "recency_days": [8, 240], "orders_per_year": [34, 1],
    "avg_basket_usd": [70.0, 50.0], "online_share": [0.9, 0.3],
})
try:
    print(predict_model(loaded, data=new_customers))
except ValueError as err:
    print("predict_model failed:", err)

# %% newdata_fix
# Workaround: run the preprocessing steps of the pipeline ourselves,
# keep the model's feature columns, and convert them to float32 (the
# number type the k-means centres were trained with). Then predict.
prep, km = loaded[:-1], loaded[-1]      # preprocessing, k-means model
X_new = prep.transform(new_customers)[km.feature_names_in_]
clusters = km.predict(X_new.astype("float32"))
print(new_customers.assign(Cluster=[f"Cluster {c}" for c in clusters])
      [["customer_id", "recency_days", "orders_per_year", "Cluster"]])
