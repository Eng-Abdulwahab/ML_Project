
import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

ROOT = Path(__file__).resolve().parents[2]

splits_dir = ROOT / "datasets" / "text" / "splits"
features_dir = ROOT / "datasets" / "text" / "features"
models_dir = ROOT / "saved_models" / "text"

features_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(splits_dir / "train.csv")
val_df = pd.read_csv(splits_dir / "validation.csv")
test_df = pd.read_csv(splits_dir / "test.csv")


X_train = train_df["message"]
X_val = val_df["message"]
X_test = test_df["message"]

y_train = train_df["label"]
y_val = val_df["label"]
y_test = test_df["label"]

vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

save_npz(features_dir / "X_train.npz", X_train_tfidf)
save_npz(features_dir / "X_val.npz", X_val_tfidf)
save_npz(features_dir / "X_test.npz", X_test_tfidf)

joblib.dump(
    vectorizer,
    models_dir / "tfidf_vectorizer.joblib"
)

y_train.to_csv(features_dir / "y_train.csv", index=False)
y_val.to_csv(features_dir / "y_val.csv", index=False)
y_test.to_csv(features_dir / "y_test.csv", index=False)


print("TF-IDF feature extraction completed!")

print("\nFeature matrix shapes:")
print("Training:", X_train_tfidf.shape)
print("Validation:", X_val_tfidf.shape)
print("Testing:", X_test_tfidf.shape)

print("\nVocabulary size:", len(vectorizer.vocabulary_))

print("\nSaved TF-IDF vectorizer successfully!")

