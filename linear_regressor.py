
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from scipy.sparse import issparse, vstack
import numpy as np
import matplotlib.pyplot as plt
import joblib


def train_linear_regression(X_train, y_train):

    model = LinearRegression()
    model.fit(X_train, y_train)

    print("\nLinear Regression Model Trained Successfully!")

    return model


def train_final_linear_regression(X_train, y_train, X_val, y_val):

    if issparse(X_train) or issparse(X_val):
        X_train_val = vstack((X_train, X_val))
    else:
        X_train_val = np.concatenate(
            (X_train, X_val), axis=0
        )

    y_train_val = np.concatenate(
        (y_train, y_val), axis=0
    )

    model = LinearRegression()
    model.fit(X_train_val, y_train_val)

    print("\nFinal Linear Regression Model Trained Successfully!")

    return model


def train_ridge_regression(X_train, y_train, X_val, y_val):

    alpha_values = [0.01, 0.1, 1, 10, 100, 1000]

    best_alpha = None
    best_mae = float("inf")

    print("\nRidge Regression - Alpha Tuning")
    print("--------------------------------")

    for alpha in alpha_values:

        model = Ridge(alpha=alpha, solver="lsqr")
        model.fit(X_train, y_train)

        y_pred = np.maximum(model.predict(X_val), 0)

        mae = mean_absolute_error(y_val, y_pred)

        print(f"Alpha: {alpha:<8} | Validation MAE: {mae:.4f}")

        if mae < best_mae:
            best_mae = mae
            best_alpha = alpha

    print("\nBest Alpha:", best_alpha)
    print("Best Validation MAE:", round(best_mae, 4))

    return best_alpha


def train_final_ridge(X_train, y_train, X_val, y_val, alpha):

    if issparse(X_train) or issparse(X_val):
        X_train_val = vstack((X_train, X_val))
    else:
        X_train_val = np.concatenate(
            (X_train, X_val), axis=0
        )

    y_train_val = np.concatenate(
        (y_train, y_val), axis=0
    )

    model = Ridge(alpha=alpha, solver="lsqr")
    model.fit(X_train_val, y_train_val)

    print("\nFinal Ridge Regression Model Trained Successfully!")

    return model


def evaluate_regression(model, X_test, y_test):

    y_pred = np.maximum(model.predict(X_test), 0)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation")
    print("----------------------------")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    return y_pred


def plot_predictions(y_test, y_pred, model_name="Regression"):

    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, y_pred, alpha=0.6)

    min_value = min(np.min(y_test), np.min(y_pred))
    max_value = max(np.max(y_test), np.max(y_pred))

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(f"{model_name}: Predicted vs Actual")

    plt.grid(True)
    plt.tight_layout()
    plt.show()


def save_linear_model(model):

    joblib.dump(model, "linear_regressor.pkl")

    print("\nLinear Regression Model Saved Successfully!")


def save_ridge_model(model):

    joblib.dump(model, "ridge_regressor.pkl")

    print("\nRidge Regression Model Saved Successfully!")
