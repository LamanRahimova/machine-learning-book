# Chapter 9: Natural Language Processing with scikit-learn and PyCaret
# Book: "Machine Learning" by Laman Rahimova
# PyCaret 3 has no NLP module, so topic modelling uses scikit-learn and
# text classification uses PyCaret's built-in TF-IDF text features.

# %% imports
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from pycaret.classification import (setup, compare_models, create_model,
                                    predict_model, plot_model,
                                    finalize_model, save_model, load_model,
                                    pull)

pd.set_option("display.width", 100)
pd.set_option("display.max_columns", 12)
pd.set_option("display.max_colwidth", 60)

# %% load
complaints = pd.read_csv("data/bank_complaints.csv")
print(complaints.shape)
print(complaints[["complaint_id", "product"]].head(3))
for t in complaints["text"].head(3):
    print("-", t)

# %% eda_products
print(complaints["product"].value_counts())

# %% eda_length
complaints["n_words"] = complaints["text"].str.split().str.len()
print(complaints["n_words"].describe().round(1))

# %% eda_words
vec = CountVectorizer(stop_words="english")
counts = vec.fit_transform(complaints["text"])
freq = pd.Series(np.asarray(counts.sum(axis=0)).ravel(),
                 index=vec.get_feature_names_out())
print(freq.sort_values(ascending=False).head(15))

# %% vectorize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
# Words that appear in almost every complaint and say nothing about the topic
custom = {"bank", "dear", "hello", "hi", "good", "morning", "dollars",
          "thank", "help", "please", "want", "acceptable"}
stop_words = list(ENGLISH_STOP_WORDS.union(custom))
vectorizer = CountVectorizer(stop_words=stop_words, min_df=5,
                             token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
dtm = vectorizer.fit_transform(complaints["text"])
print("Document-term matrix:", dtm.shape)

# %% lda
lda = LatentDirichletAllocation(n_components=5, random_state=42,
                                learning_method="batch", max_iter=50)
doc_topics = lda.fit_transform(dtm)
words = vectorizer.get_feature_names_out()
for k, weights in enumerate(lda.components_):
    top = words[np.argsort(weights)[::-1][:8]]
    print(f"Topic {k}: {', '.join(top)}")

# %% assign_topics
complaints["topic"] = doc_topics.argmax(axis=1)
complaints["topic_share"] = doc_topics.max(axis=1).round(2)
print(complaints[["complaint_id", "product", "topic", "topic_share"]]
      .head(4))
print()
print(pd.crosstab(complaints["product"], complaints["topic"]))

# %% plot_topics
fig, axes = plt.subplots(1, 5, figsize=(11, 3.0), sharex=False)
for k, ax in enumerate(axes):
    order = np.argsort(lda.components_[k])[::-1][:8]
    ax.barh(words[order][::-1], lda.components_[k][order][::-1],
            color=["#1F4FA3", "#F5B700", "#1E8A5A", "#111418",
                   "#6B7280"][k])
    ax.set_title(f"Topic {k}", fontsize=9)
    ax.tick_params(labelsize=7)
plt.tight_layout()
plt.show()

# %% clf_setup
data = complaints[["text", "product"]]
s = setup(data=data, target="product", text_features=["text"],
          train_size=0.8, session_id=42, verbose=False)
info = pull()
print(info[info["Description"] != "Target mapping"].iloc[:10]
      .to_string(index=False))

# %% clf_compare
best = compare_models(include=["lr", "nb", "ridge", "svm", "rf", "dt"],
                      sort="F1", verbose=False)
print(pull()[["Model", "Accuracy", "Recall", "Prec.", "F1"]]
      .to_string())

# %% clf_create
lr = create_model("lr", verbose=False)
print(pull().loc[["Mean", "Std"], ["Accuracy", "Recall", "Prec.", "F1"]])

# %% clf_holdout
holdout = predict_model(lr, verbose=False)
print(pull()[["Model", "Accuracy", "Recall", "Prec.", "F1"]]
      .to_string(index=False))

# %% plot_confusion
plot_model(lr, plot="confusion_matrix")

# %% new_text
new = pd.DataFrame({"text": [
    "The app freezes when I try to pay my electricity bill.",
    "Why did my credit card interest go up this month?",
    "I need my savings back but the branch says I must wait.",
]})
pred = predict_model(lr, data=new, verbose=False)
for text, label, score in zip(pred["text"], pred["prediction_label"],
                              pred["prediction_score"]):
    print(f"{label:16s} {score:.2f}  {text}")

# %% finalize
import joblib
final_clf = finalize_model(lr)
save_model(final_clf, "models/complaint_classifier")
joblib.dump({"vectorizer": vectorizer, "lda": lda},
            "models/complaint_topic_model.joblib")
print("Topic model saved.")
