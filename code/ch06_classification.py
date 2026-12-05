# Chapter 6: Classification with PyCaret
# Book: "Machine Learning" by Laman Rahimova
# Run from the companion folder:  python code/ch06_classification.py

# %% imports
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
from pycaret.classification import (setup, compare_models, create_model,
                                    tune_model, predict_model, plot_model,
                                    finalize_model, save_model, load_model,
                                    pull)

pd.set_option("display.width", 88)
pd.set_option("display.max_columns", 12)

# %% load
df = pd.read_csv("data/loan_default.csv")
print(df.shape)
print(df.head())

# %% info
df.info()

# %% target
counts = df["default"].value_counts()
print(counts)
print(f"\nDefault rate: {df['default'].mean():.1%}")

# %% describe
print(df.describe().round(2).T[["mean", "std", "min", "50%", "max"]])

# %% rate_by_band
bands = pd.cut(df["credit_score"], bins=[300, 600, 650, 700, 750, 850],
               include_lowest=True)
print(df.groupby(bands, observed=True)["default"]
        .agg(["count", "mean"]).round(3))

# %% rate_by_cat
for col in ["home_ownership", "purpose"]:
    print(df.groupby(col)["default"].mean().sort_values().round(3), "\n")

# %% boxplot
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
for ax, col in zip(axes, ["credit_score", "debt_to_income"]):
    data = [df.loc[df["default"] == k, col] for k in (0, 1)]
    box = ax.boxplot(data, labels=["no default (0)", "default (1)"],
                     patch_artist=True, widths=0.5)
    for patch, color in zip(box["boxes"], ["#1F4FA3", "#F5B700"]):
        patch.set_facecolor(color)
    ax.set_title(col)
plt.tight_layout()
plt.show()

# %% setup
s = setup(data=df, target="default", train_size=0.8,
          normalize=True, session_id=42, verbose=False)
info = pull()
print(info.iloc[:12].to_string(index=False))

# %% compare
best = compare_models(sort="AUC", verbose=False)
results = pull()
print(results[["Model", "Accuracy", "AUC", "Recall", "Prec.", "F1"]]
      .to_string())
print("\nBest model:", best)

# %% create
lr = create_model("lr", verbose=False)
print(pull().loc[["Mean", "Std"],
                 ["Accuracy", "AUC", "Recall", "Prec.", "F1"]])

# %% tune
tuned_lr = tune_model(lr, optimize="AUC", n_iter=25, verbose=False)
print(pull().loc[["Mean", "Std"],
                 ["Accuracy", "AUC", "Recall", "Prec.", "F1"]])
print("\n", tuned_lr)

# %% holdout
holdout = predict_model(tuned_lr, verbose=False)
print(pull()[["Model", "Accuracy", "AUC", "Recall", "Prec.", "F1"]]
      .to_string(index=False))
print()
print(holdout[["credit_score", "debt_to_income", "default",
               "prediction_label", "prediction_score"]].head())

# %% newdata
applicants = pd.DataFrame({
    "age": [29, 47], "income": [38000, 92000],
    "employment_years": [1.5, 12.0], "loan_amount": [24000, 15000],
    "term_months": [60, 24], "debt_to_income": [0.52, 0.18],
    "credit_score": [590, 760], "late_payments_2y": [3, 0],
    "home_ownership": ["rent", "own"],
    "purpose": ["business", "car"],
})
pred = predict_model(tuned_lr, data=applicants, raw_score=True,
                     verbose=False)
print(pred[["credit_score", "prediction_label",
            "prediction_score_0", "prediction_score_1"]].round(3))

# %% threshold
from sklearn.metrics import confusion_matrix
y_true = holdout["default"]
scores = predict_model(tuned_lr, raw_score=True,
                       verbose=False)["prediction_score_1"]
for t in [0.5, 0.3, 0.2]:
    y_pred = (scores >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"threshold={t:.1f}  TP={tp:3d}  FN={fn:3d}  FP={fp:3d}  "
          f"TN={tn:3d}  recall={tp / (tp + fn):.2f}  "
          f"precision={tp / (tp + fp):.2f}")

# %% plot_auc
plot_model(tuned_lr, plot="auc")

# %% plot_confusion
plot_model(tuned_lr, plot="confusion_matrix")

# %% plot_feature
plot_model(tuned_lr, plot="feature")

# %% finalize
final_lr = finalize_model(tuned_lr)
save_model(final_lr, "models/loan_default_model")

# %% load_model
loaded = load_model("models/loan_default_model")
check = predict_model(loaded, data=applicants, verbose=False)
print(check[["credit_score", "prediction_label", "prediction_score"]])
