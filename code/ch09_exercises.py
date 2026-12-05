# Chapter 9: solutions to the exercises (Machine Learning, Laman Rahimova)

# %% ex_setup
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation
from pycaret.classification import setup, create_model, predict_model, pull
pd.set_option("display.width", 100)
pd.set_option("display.max_colwidth", 80)
complaints = pd.read_csv("data/bank_complaints.csv")
custom = {"bank", "dear", "hello", "hi", "good", "morning", "dollars",
          "thank", "help", "please", "want", "acceptable"}
vectorizer = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS.union(custom)),
                             min_df=5, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
dtm = vectorizer.fit_transform(complaints["text"])
words = vectorizer.get_feature_names_out()

# %% ex91
for k in [3, 8]:
    lda = LatentDirichletAllocation(n_components=k, random_state=42,
                                    max_iter=50).fit(dtm)
    print(f"--- {k} topics")
    for t, w in enumerate(lda.components_):
        print(f"Topic {t}: {', '.join(words[np.argsort(w)[::-1][:6]])}")

# %% ex92
data = complaints[["text", "product"]]
for method in ["tf-idf", "bow"]:
    setup(data=data, target="product", text_features=["text"],
          text_features_method=method, train_size=0.8, session_id=42,
          verbose=False)
    create_model("lr", verbose=False)
    m = pull().loc["Mean"]
    print(f"{method:7s} accuracy={m['Accuracy']:.4f}  F1={m['F1']:.4f}")

# %% ex93
setup(data=data, target="product", text_features=["text"],
      train_size=0.8, session_id=42, verbose=False)
lr = create_model("lr", verbose=False)
test_pred = predict_model(lr, verbose=False)
wrong = test_pred[test_pred["product"] != test_pred["prediction_label"]]
print(f"{len(wrong)} of {len(test_pred)} test complaints misclassified\n")
for _, row in wrong.head(5).iterrows():
    print(f"actual={row['product']}, predicted={row['prediction_label']}")
    print(f"  {row['text']}")
