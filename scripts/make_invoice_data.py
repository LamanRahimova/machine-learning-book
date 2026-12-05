"""Synthetic supplier-invoice dataset with planted anomalies for Chapter 8.
SYNTHETIC DATA created for "Machine Learning" by Laman Rahimova. Column names follow common ERP practice."""
import numpy as np, pandas as pd
rng = np.random.default_rng(808)
n = 2000
vendors = [f"V{i:03d}" for i in range(1, 41)]
vendor = rng.choice(vendors, n)
vendor_scale = {v: rng.lognormal(8, 0.6) for v in vendors}
amount = np.array([vendor_scale[v] for v in vendor]) * rng.lognormal(0, 0.25, n)
qty = np.clip(rng.poisson(40, n), 1, None)
unit_price = amount / qty
days_to_pay = np.clip(rng.normal(30, 6, n), 5, 60).round()
posting_hour = np.clip(rng.normal(13, 2.2, n), 7, 19).round()
approval_level = np.where(amount > 10000, 2, 1)
is_anomaly = np.zeros(n, int)
idx = rng.choice(n, 40, replace=False)            # 2% planted anomalies, four kinds
k = np.array_split(idx, 4)
amount[k[0]] *= rng.uniform(6, 12, len(k[0]))      # extreme amounts
days_to_pay[k[1]] = rng.uniform(0, 2, len(k[1])).round()   # paid almost immediately
posting_hour[k[2]] = rng.choice([1, 2, 3, 23], len(k[2]))  # posted at night
unit_price[k[3]] *= rng.uniform(4, 8, len(k[3]))   # price far above the vendor's normal
amount[k[3]] = unit_price[k[3]] * qty[k[3]]
approval_level[k[0]] = 1                            # big amount but low approval level
is_anomaly[idx] = 1
df = pd.DataFrame(dict(invoice_id=[f"INV{i:06d}" for i in range(1, n + 1)], vendor_id=vendor,
    amount_usd=amount.round(2), quantity=qty, unit_price_usd=(amount / qty).round(2),
    days_to_pay=days_to_pay.astype(int), posting_hour=posting_hour.astype(int), approval_level=approval_level))
df.to_csv("supplier_invoices.csv", index=False)
df.assign(is_anomaly=is_anomaly)[["invoice_id", "is_anomaly"]].to_csv("supplier_invoices_labels.csv", index=False)
print(df.shape, "planted anomalies:", is_anomaly.sum())
