from pathlib import Path
import pandas as pd
import tarfile
import urllib.request
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, classification_report

def loading_data():
    project_root = Path(__file__).resolve().parents[3]   # ML_Project
    path = project_root / "datasets" / "text" / "SMSSpamCollection"
    # path = Path("SMSSpamCollection")
    return pd.read_csv(path, sep="\t", header=None, names=["label", "message"])
spam  = loading_data()
X = spam["message"]
y = (spam["label"] == "spam").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
log_reg = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression(random_state=42, max_iter=1000),
)
log_reg.fit(X_train, y_train)

# print("test accuracy:", log_reg.score(X_test, y_test))
y_pred = log_reg.predict(X_test)
# print(confusion_matrix(y_test, y_pred))
# print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

# print(spam.head())
# print(spam.label)
# print(spam["label"].value_counts())
print(spam.info())
# train_set, test_set = train_test_split(housing, test_size=0.2, random_state=42)