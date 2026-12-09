from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from scipy.sparse import issparse, vstack

import numpy as np
import matplotlib.pyplot as plt
import joblib


def train_knn(X_train, y_train, X_val, y_val):

    best_mae = float("inf")
    best_params = {}

    for k in range(1, 31, 2):

        for weights in ["uniform", "distance"]:

            for p in [1, 2]:

                model = KNeighborsRegressor(
                    n_neighbors=k,
                    weights=weights,
                    p=p
                )

                model.fit(X_train, y_train)

                predictions = model.predict(X_val)

                mae = mean_absolute_error(
                    y_val,
                    predictions
                )

                print(
                    f"K={k}, weights={weights}, "
                    f"p={p}, MAE={mae:.4f}"
                )

                if mae < best_mae:

                    best_mae = mae

                    best_params = {
                        "k": k,
                        "weights": weights,
                        "p": p
                    }

    print("\nBest Parameters:", best_params)
    print(f"Best Validation MAE: {best_mae:.4f}")

    return best_params


def train_final_knn(
    X_train, y_train,
    X_val, y_val,
    best_params
):

    if issparse(X_train) or issparse(X_val):

        X_train_val = vstack(
            (X_train, X_val)
        )

    else:

        X_train_val = np.concatenate(
            (X_train, X_val),
            axis=0
        )

    y_train_val = np.concatenate(
        (y_train, y_val),
        axis=0
    )

    final_model = KNeighborsRegressor(
        n_neighbors=best_params["k"],
        weights=best_params["weights"],
        p=best_params["p"]
    )

    final_model.fit(
        X_train_val,
        y_train_val
    )

    print("\nFinal KNN Model Trained Successfully!")
    print("Final Model Parameters:", best_params)

    return final_model


def evaluate_knn(model, X_test, y_test):

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(
        y_test,
        y_pred
    )

    print("\nKNN Regressor Evaluation")
    print("------------------------")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    return y_pred


def plot_predictions(y_test, y_pred):

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        y_pred,
        alpha=0.6
    )

    min_value = min(
        np.min(y_test),
        np.min(y_pred)
    )

    max_value = max(
        np.max(y_test),
        np.max(y_pred)
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")

    plt.title("KNN: Predicted vs Actual")

    plt.grid(True)
    plt.tight_layout()
    plt.show()


def save_knn_model(model):

    joblib.dump(
        model,
        "knn_regressor.pkl"
    )

    print("\nKNN Model Saved Successfully!")