import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.numerical.cleaning import build_preprocessor, clean_numerical_data

DATA_PATH = ROOT / "datasets" / "numerical" / "train.csv"
MODELS_DIR = ROOT / "saved_models" / "numerical"
SEED = 42


def load_numerical_data(save_preprocessor=True):
    df = pd.read_csv(DATA_PATH)
    X, y = clean_numerical_data(df)

    valid = y.notna() & (y >= 1000) & (y <= 1_000_000)
    X = X.loc[valid]
    y = y.loc[valid]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train)
    X_val = preprocessor.transform(X_val)
    X_test = preprocessor.transform(X_test)

    if save_preprocessor:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")

    print("Training Shape:", X_train.shape)
    print("Validation Shape:", X_val.shape)
    print("Testing Shape:", X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor


if __name__ == "__main__":
    load_numerical_data(save_preprocessor=True)
    print("Preprocessor saved to:", MODELS_DIR / "preprocessor.joblib")