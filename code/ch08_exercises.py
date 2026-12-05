# Chapter 8: solutions to the exercises (Machine Learning, Laman Rahimova)

# %% ex_setup
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from pycaret.anomaly import setup, create_model, assign_model
pd.set_option("display.width", 88)
invoices = pd.read_csv("data/supplier_invoices.csv")
labels = pd.read_csv("data/supplier_invoices_labels.csv")
for col, base in [("price_vs_vendor", "unit_price_usd"),
                  ("amount_vs_vendor", "amount_usd")]:
    med = invoices.groupby("vendor_id")[base].transform("median")
    invoices[col] = (invoices[base] / med).round(2)

def evaluate(model, data):
    r = data[["invoice_id"]].join(assign_model(model)) \
            .merge(labels, on="invoice_id")
    return (precision_score(r["is_anomaly"], r["Anomaly"]),
            recall_score(r["is_anomaly"], r["Anomaly"]), r["Anomaly"].sum())

# %% ex81
setup(data=invoices, ignore_features=["invoice_id", "vendor_id"],
      normalize=True, session_id=42, verbose=False)
for frac in [0.01, 0.02, 0.05]:
    p, r, n = evaluate(create_model("lof", fraction=frac), invoices)
    print(f"fraction={frac:.2f}  flagged={n:3d}  precision={p:.2f}  "
          f"recall={r:.2f}")

# %% ex82
plain = invoices.drop(columns=["price_vs_vendor", "amount_vs_vendor"])
setup(data=plain, ignore_features=["invoice_id", "vendor_id"],
      normalize=True, session_id=42, verbose=False)
for model_id in ["lof", "iforest"]:
    p, r, n = evaluate(create_model(model_id, fraction=0.02), plain)
    print(f"{model_id:8s} without vendor features: precision={p:.2f}  "
          f"recall={r:.2f}")

# %% ex83
rule = ((invoices["days_to_pay"] <= 2) | (invoices["posting_hour"] < 6)
        | (invoices["posting_hour"] > 21)
        | (invoices["amount_vs_vendor"] > 4)
        | (invoices["price_vs_vendor"] > 3)).astype(int)
r = invoices[["invoice_id"]].assign(flag=rule).merge(labels, on="invoice_id")
print(f"Rule flags: {rule.sum()}")
print(f"Precision:  {precision_score(r['is_anomaly'], r['flag']):.2f}")
print(f"Recall:     {recall_score(r['is_anomaly'], r['flag']):.2f}")
