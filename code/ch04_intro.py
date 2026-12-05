# Chapter 4: A Brief Introduction to Machine Learning
# Book: "Machine Learning" by Laman Rahimova
# Small demonstrations of the three categories of machine learning.

# %% imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# %% supervised_data
# Synthetic data: monthly marketing spend and sales of 60 stores
rng = np.random.default_rng(4)
spend = rng.uniform(5, 50, 60).round(1)                 # thousand USD
sales = (40 + 3.2 * spend + rng.normal(0, 12, 60)).round(1)
stores = pd.DataFrame({"marketing_spend": spend, "sales": sales})
print(stores.head())

# %% supervised_fit
X = stores[["marketing_spend"]]       # features (a table)
y = stores["sales"]                   # target (one column)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=4)

model = LinearRegression()
model.fit(X_train, y_train)           # learn from labelled examples
print(f"Intercept:   {model.intercept_:.2f}")
print(f"Coefficient: {model.coef_[0]:.2f}")
print(f"Test MAE:    {mean_absolute_error(y_test, model.predict(X_test)):.2f}")

# %% supervised_predict
new_stores = pd.DataFrame({"marketing_spend": [10, 30]})
print(model.predict(new_stores).round(1))

# %% unsupervised
# Synthetic customers: yearly orders and average basket (no labels)
rng = np.random.default_rng(7)
centers = np.array([[4, 30], [20, 25], [8, 120]])
customers = np.vstack([rng.normal(c, [2.0, 8.0], (50, 2)) for c in centers])

kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
labels = kmeans.fit_predict(customers)   # no target is given
print(np.bincount(labels))
print(kmeans.cluster_centers_.round(1))

# %% unsupervised_plot
fig, ax = plt.subplots(figsize=(6.5, 3.6))
colors = np.array(["#1F4FA3", "#F5B700", "#1E8A5A"])
ax.scatter(customers[:, 0], customers[:, 1], c=colors[labels], s=14)
ax.set_xlabel("Orders per year")
ax.set_ylabel("Average basket (USD)")
ax.set_title("Three customer groups found by k-means")
plt.show()

# %% reinforcement
# A tiny reinforcement-learning example: an agent chooses one of three
# advertising channels each day and learns from the reward (clicks).
rng = np.random.default_rng(1)
true_click_rate = np.array([0.03, 0.05, 0.08])   # unknown to the agent
estimates = np.ones(3)    # start optimistic: every channel looks good
counts = np.zeros(3)
epsilon = 0.1                                     # share of exploring days

for day in range(5000):
    if rng.random() < epsilon:
        channel = rng.integers(3)                 # explore
    else:
        channel = int(np.argmax(estimates))       # exploit
    reward = rng.random() < true_click_rate[channel]
    counts[channel] += 1
    estimates[channel] += (reward - estimates[channel]) / counts[channel]

print("Days per channel:  ", counts.astype(int))
print("Estimated rates:   ", estimates.round(3))
