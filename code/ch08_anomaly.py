# Chapter 8: Anomaly Detection with PyCaret
# Book: "Machine Learning" by Laman Rahimova
# Run from the companion folder:  python code/ch08_anomaly.py

# %% imports
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
from pycaret.anomaly import (setup, create_model, assign_model,
                             plot_model, predict_model, save_model,
                             load_model, pull)

pd.set_option("display.width", 88)
pd.set_option("display.max_columns", 12)

# %% load
invoices = pd.read_csv("data/supplier_invoices.csv")
print(invoices.shape)
print(invoices.head())

# %% describe
print(invoices.describe().round(1).T)

# %% hist
cols = ["amount_usd", "unit_price_usd", "days_to_pay", "posting_hour"]
fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
for ax, col in zip(axes, cols):
    ax.hist(invoices[col], bins=40, color="#1F4FA3")
    ax.set_title(col, fontsize=9)
plt.tight_layout()
plt.show()

# %% vendor_features
# Compare each invoice with what is normal for its own vendor
vendor_median_price = invoices.groupby("vendor_id")["unit_price_usd"] \
                              .transform("median")
vendor_median_amount = invoices.groupby("vendor_id")["amount_usd"] \
                               .transform("median")
invoices["price_vs_vendor"] = (invoices["unit_price_usd"]
                               / vendor_median_price).round(2)
invoices["amount_vs_vendor"] = (invoices["amount_usd"]
                                / vendor_median_amount).round(2)
print(invoices[["vendor_id", "unit_price_usd", "price_vs_vendor",
                "amount_vs_vendor"]].describe().round(2))

# %% setup
s = setup(data=invoices,
          ignore_features=["invoice_id", "vendor_id"],
          normalize=True, session_id=42, verbose=False)
print(pull().iloc[:8].to_string(index=False))

# %% create
iforest = create_model("iforest", fraction=0.02)
print(iforest)

# %% assign
# assign_model() drops the ignored ID columns, so we add them back
scored = invoices[["invoice_id", "vendor_id"]].join(assign_model(iforest))
print(scored["Anomaly"].value_counts())
print()
top = scored.sort_values("Anomaly_Score", ascending=False)
print(top[["invoice_id", "amount_vs_vendor", "price_vs_vendor",
           "days_to_pay", "posting_hour", "Anomaly_Score"]].head(8))

# %% evaluate
from sklearn.metrics import confusion_matrix, precision_score, recall_score
labels = pd.read_csv("data/supplier_invoices_labels.csv")
check = scored.merge(labels, on="invoice_id")
tn, fp, fn, tp = confusion_matrix(check["is_anomaly"],
                                  check["Anomaly"]).ravel()
print(f"Flagged: {tp + fp}   correct (TP): {tp}   false alarms (FP): {fp}")
print(f"Missed (FN): {fn}   normal and not flagged (TN): {tn}")
print(f"Precision: {precision_score(check['is_anomaly'], check['Anomaly']):.2f}")
print(f"Recall:    {recall_score(check['is_anomaly'], check['Anomaly']):.2f}")

# %% compare_algos
for model_id in ["iforest", "lof", "knn", "svm"]:
    m = create_model(model_id, fraction=0.02)
    r = (invoices[["invoice_id"]].join(assign_model(m))
                                 .merge(labels, on="invoice_id"))
    p = precision_score(r["is_anomaly"], r["Anomaly"])
    rc = recall_score(r["is_anomaly"], r["Anomaly"])
    print(f"{model_id:8s} precision={p:.2f}  recall={rc:.2f}")

# %% choose_lof
lof = create_model("lof", fraction=0.02)
scored = invoices[["invoice_id", "vendor_id"]].join(assign_model(lof))
check = scored.merge(labels, on="invoice_id")
tn, fp, fn, tp = confusion_matrix(check["is_anomaly"],
                                  check["Anomaly"]).ravel()
print(lof)
print(f"\nFlagged: {tp + fp}   correct (TP): {tp}   false alarms (FP): {fp}"
      f"   missed (FN): {fn}")
top = scored.sort_values("Anomaly_Score", ascending=False)
print()
print(top[["invoice_id", "amount_vs_vendor", "price_vs_vendor",
           "days_to_pay", "posting_hour", "Anomaly_Score"]].head(8))

# %% plot_scatter
fig, ax = plt.subplots(figsize=(6.5, 3.8))
normal = scored[scored["Anomaly"] == 0]
flagged = scored[scored["Anomaly"] == 1]
ax.scatter(normal["amount_vs_vendor"], normal["days_to_pay"], s=8,
           color="#1F4FA3", alpha=0.5, label="normal")
ax.scatter(flagged["amount_vs_vendor"], flagged["days_to_pay"], s=30,
           color="#F5B700", edgecolor="#111418", label="flagged")
ax.set_xscale("log")
ax.set_xlabel("Amount compared with vendor median (log scale)")
ax.set_ylabel("Days to pay")
ax.legend(frameon=False)
ax.set_title("Invoices flagged by Local Outlier Factor")
plt.show()

# %% plot_score
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.hist(scored["Anomaly_Score"], bins=60, color="#1E8A5A")
cut = flagged["Anomaly_Score"].min()
ax.axvline(cut, color="#111418", linestyle="--")
ax.set_xlabel("Anomaly score")
ax.set_ylabel("Invoices")
ax.set_title(f"Score distribution (flag threshold = {cut:.3f})")
plt.show()

# %% save
save_model(lof, "models/invoice_anomaly_model")

# %% newdata
loaded = load_model("models/invoice_anomaly_model")
new_invoices = pd.DataFrame({
    "invoice_id": ["NEW001", "NEW002"], "vendor_id": ["V007", "V007"],
    "amount_usd": [3100.0, 3050.0], "quantity": [40, 38],
    "unit_price_usd": [77.5, 80.3], "days_to_pay": [29, 1],
    "posting_hour": [11, 2], "approval_level": [1, 1],
    "price_vs_vendor": [1.02, 1.05], "amount_vs_vendor": [1.0, 0.98],
})
result = predict_model(loaded, data=new_invoices)
print(new_invoices[["invoice_id"]].join(
    result[["days_to_pay", "posting_hour", "Anomaly", "Anomaly_Score"]]))
