import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
]

CATEGORICAL_COLUMNS = [
    "Manufacturer",
    "Category",
    "Fuel type",
    "Gear box type",
    "Drive wheels",
    "Doors",
    "Wheel",
    "Color",
]

FEATURE_COLUMNS = NUMERICAL_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS


def clean_numerical_data(df):
    data = df.copy()

    data["Levy"] = pd.to_numeric(
        data["Levy"].replace("-", np.nan),
        errors="coerce",
    )

    data["Engine volume"] = (
        data["Engine volume"]
        .astype(str)
        .str.extract(r"(\d+\.?\d*)")[0]
    )
    data["Engine volume"] = pd.to_numeric(data["Engine volume"], errors="coerce")

    data["Mileage"] = (
        data["Mileage"]
        .astype(str)
        .str.replace(" km", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    data["Mileage"] = pd.to_numeric(data["Mileage"], errors="coerce")

    for col in ["Prod. year", "Cylinders", "Airbags"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["Leather interior"] = (
        data["Leather interior"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    X = data[FEATURE_COLUMNS].copy()

    if "Price" in data.columns and data["Price"].notna().any():
        y = pd.to_numeric(data["Price"], errors="coerce")
    else:
        y = None

    return X, y


def build_preprocessor():
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_COLUMNS),
        ("binary", binary_pipeline, BINARY_COLUMNS),
        ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
    ])