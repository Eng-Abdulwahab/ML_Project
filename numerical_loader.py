
import pandas as pd
from sklearn.model_selection import train_test_split

from numerical_processing import (
    clean_numerical_data,
    build_preprocessor
)


def load_numerical_data():

    df = pd.read_csv("train.csv")

    X, y = clean_numerical_data(df)

    valid_rows = y.notna()

    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    valid_prices = (y >= 1000) & (y <= 1000000)

    X = X.loc[valid_prices]
    y = y.loc[valid_prices]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42
    )

    preprocessor = build_preprocessor()

    X_train = preprocessor.fit_transform(X_train)

    X_val = preprocessor.transform(X_val)
    X_test = preprocessor.transform(X_test)

    print("Training Shape:", X_train.shape)
    print("Validation Shape:", X_val.shape)
    print("Testing Shape:", X_test.shape)

    print("Maximum Training Price:", y_train.max())
    print("Minimum Training Price:", y_train.min())

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        preprocessor
    )
