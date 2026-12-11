
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "datasets" / "numerical"

TRAIN_PATH = DATA_DIR / "cleaned_train.csv"

OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


NUMERICAL_COLUMNS = [
    "Prod. year",
    "Cylinders",
    "Airbags",
    "Levy",
    "Engine volume",
    "Mileage",
]

BINARY_COLUMNS = [
    "Leather interior",
    "Turbo",
    "Levy_missing",
    "Mileage_missing",
    "Engine_volume_missing",
]

CATEGORICAL_COLUMNS = [
    "Manufacturer",
    "Model",
    "Category",
    "Fuel type",
    "Gear box type",
    "Drive wheels",
    "Doors",
    "Wheel",
    "Color",
]

FEATURE_COLUMNS = (
    NUMERICAL_COLUMNS
    + BINARY_COLUMNS
    + CATEGORICAL_COLUMNS
)


train_df = pd.read_csv(TRAIN_PATH)

print("Dataset:", train_df.shape)


y = train_df["Price"]
ids = train_df["ID"]

X = train_df[FEATURE_COLUMNS].copy()


X["Leather interior"] = (
    X["Leather interior"]
    .str.lower()
    .map({
        "yes": 1,
        "no": 0
    })
)

# SPLIT DATA
# 70% TRAIN
# 15% VALIDATION
# 15% TEST

# First: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp, train_ids, temp_ids = (
    train_test_split(
        X,
        y,
        ids,
        test_size=0.30,
        random_state=42
    )
)

# Second: divide remaining 30% equally
X_val, X_test, y_val, y_test, val_ids, test_ids = (
    train_test_split(
        X_temp,
        y_temp,
        temp_ids,
        test_size=0.50,
        random_state=42
    )
)

print("\n========== DATA SPLITTING ==========")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# Numerical:
# Missing values -> median
# Scaling -> StandardScaler

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])


# Binary:
# Missing values -> most frequent

binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
])


# Categorical:
# Missing values -> most frequent
# Encoding -> One-Hot Encoding

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])


preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, NUMERICAL_COLUMNS),
    ("binary", binary_pipeline, BINARY_COLUMNS),
    ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
])


print("\nFitting preprocessing transformations...")

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same transformations to other splits
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)


save_npz(
    OUTPUT_DIR / "X_train_processed.npz",
    csr_matrix(X_train_processed)
)

save_npz(
    OUTPUT_DIR / "X_val_processed.npz",
    csr_matrix(X_val_processed)
)

save_npz(
    OUTPUT_DIR / "X_test_processed.npz",
    csr_matrix(X_test_processed)
)

y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_val.to_csv(OUTPUT_DIR / "y_val.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

train_ids.to_csv(OUTPUT_DIR / "train_ids.csv", index=False)
val_ids.to_csv(OUTPUT_DIR / "validation_ids.csv", index=False)
test_ids.to_csv(OUTPUT_DIR / "test_ids.csv", index=False)



joblib.dump(
    preprocessor,
    OUTPUT_DIR / "preprocessor.joblib"
)


feature_names = preprocessor.get_feature_names_out()

pd.Series(feature_names, name="Feature").to_csv(
    OUTPUT_DIR / "feature_names.csv",
    index=False
)

print("\n========== PREPROCESSING COMPLETED ==========")

print("Processed training shape:", X_train_processed.shape)
print("Processed validation shape:", X_val_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nTarget files saved:")
print("y_train.csv")
print("y_val.csv")
print("y_test.csv")

print("\nFiles saved in:", OUTPUT_DIR)
