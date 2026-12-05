# Chapter 6: solutions to the exercises (Machine Learning, Laman Rahimova)

# %% ex_setup
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from pycaret.classification import (setup, create_model, tune_model,
                                    predict_model, plot_model, pull)
pd.set_option("display.width", 88)
df = pd.read_csv("data/loan_default.csv")
s = setup(data=df, target="default", train_size=0.8, normalize=True,
          session_id=42, verbose=False)
lr = create_model("lr", verbose=False)

# %% ex61
tp, fn, fp, tn = 40, 10, 60, 890
accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1:        {f1:.3f}")

# %% ex62
tuned_recall = tune_model(lr, optimize="Recall",
                          custom_grid={"class_weight": [None, "balanced"]},
                          verbose=False)
print(pull().loc[["Mean"], ["Accuracy", "AUC", "Recall", "Prec.", "F1"]])
print(tuned_recall.get_params()["class_weight"])

# %% ex63
gbc = create_model("gbc", verbose=False)
for model in [lr, gbc]:
    predict_model(model, verbose=False)
    print(pull()[["Model", "Accuracy", "AUC", "Recall", "F1"]]
          .to_string(index=False, header=(model is lr)))
plot_model(gbc, plot="feature")

# %% ex64
scored = predict_model(lr, raw_score=True, verbose=False)
y_true, p1 = scored["default"], scored["prediction_score_1"]
rows = []
for t in np.arange(0.05, 0.61, 0.05):
    tn, fp, fn, tp = confusion_matrix(y_true, (p1 >= t).astype(int)).ravel()
    rows.append({"threshold": round(t, 2), "FN": fn, "FP": fp,
                 "cost_usd": fn * 10_000 + fp * 1_500})
costs = pd.DataFrame(rows)
print(costs.to_string(index=False))
best = costs.loc[costs["cost_usd"].idxmin()]
print(f"\nLowest cost at threshold {best['threshold']}: "
      f"USD {best['cost_usd']:,.0f}")
