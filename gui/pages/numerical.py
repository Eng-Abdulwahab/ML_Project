import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.utils import load_joblib
from preprocessing.numerical.cleaning import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    clean_numerical_data,
)

DATA_PATH = ROOT / "datasets" / "numerical" / "train.csv"
MODELS_DIR = ROOT / "saved_models" / "numerical"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
SEED = 42

MODEL_FILES = {
    "KNN Regressor": MODELS_DIR / "knn_regressor.joblib",
    "Linear Regression": MODELS_DIR / "linear_regression.joblib",
    "Ridge Regression": MODELS_DIR / "ridge_regression.joblib",
}

st.title("Car Price Predictor")


@st.cache_data
def load_test_split():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    prices = pd.to_numeric(df["Price"], errors="coerce")
    valid = prices.notna() & (prices >= 1000) & (prices <= 1_000_000)
    df_valid = df.loc[valid].copy()
    _, df_temp = train_test_split(df_valid, test_size=0.30, random_state=SEED)
    _, df_test = train_test_split(df_temp, test_size=0.50, random_state=SEED)
    return df_test.reset_index(drop=True)


def options_with_current(base_options, current_val):
    if current_val not in base_options:
        return [current_val] + base_options
    return base_options


def parse_car_row(row):
    levy_raw = str(row["Levy"]).strip()
    levy_num = pd.to_numeric(levy_raw, errors="coerce")
    levy_unknown = levy_raw == "-" or pd.isna(levy_num)
    levy_val = 0 if levy_unknown else max(int(round(float(levy_num))), 0)

    eng_match = re.search(r"(\d+\.?\d*)", str(row["Engine volume"]))
    eng_val = max(float(eng_match.group(1)), 0.5) if eng_match else 2.0

    mileage_str = str(row["Mileage"]).replace(" km", "").replace(",", "").strip()
    mileage_num = pd.to_numeric(mileage_str, errors="coerce")
    mileage_val = 0 if pd.isna(mileage_num) else max(int(round(float(mileage_num))), 0)

    prod_year = pd.to_numeric(row["Prod. year"], errors="coerce")
    prod_year = 2018 if pd.isna(prod_year) else min(max(int(prod_year), 1900), 2030)

    cylinders = pd.to_numeric(row["Cylinders"], errors="coerce")
    cylinders = 4 if pd.isna(cylinders) else max(int(round(float(cylinders))), 1)

    airbags = pd.to_numeric(row["Airbags"], errors="coerce")
    airbags = 4 if pd.isna(airbags) else max(int(round(float(airbags))), 0)

    leather_raw = str(row["Leather interior"]).strip().lower()
    leather = "Yes" if leather_raw == "yes" else "No"

    return {
        "Manufacturer": str(row["Manufacturer"]),
        "Category": str(row["Category"]),
        "Prod. year": prod_year,
        "Mileage": mileage_val,
        "Levy_unknown": levy_unknown,
        "Levy": levy_val,
        "Engine volume": eng_val,
        "Cylinders": cylinders,
        "Airbags": airbags,
        "Fuel type": str(row["Fuel type"]),
        "Gear box type": str(row["Gear box type"]),
        "Drive wheels": str(row["Drive wheels"]),
        "Doors": str(row["Doors"]),
        "Wheel": str(row["Wheel"]),
        "Color": str(row["Color"]),
        "Leather interior": leather,
    }


def init_defaults(cat_options):
    defaults = {
        "Manufacturer": "TOYOTA" if "TOYOTA" in cat_options["Manufacturer"] else cat_options["Manufacturer"][0],
        "Category": "Sedan" if "Sedan" in cat_options["Category"] else cat_options["Category"][0],
        "Prod. year": 2018,
        "Mileage": 85000,
        "Levy_unknown": False,
        "Levy": 779,
        "Engine volume": 2.5,
        "Cylinders": 4,
        "Airbags": 8,
        "Fuel type": "Hybrid" if "Hybrid" in cat_options["Fuel type"] else cat_options["Fuel type"][0],
        "Gear box type": "Automatic" if "Automatic" in cat_options["Gear box type"] else cat_options["Gear box type"][0],
        "Drive wheels": "Front" if "Front" in cat_options["Drive wheels"] else cat_options["Drive wheels"][0],
        "Doors": "04-May" if "04-May" in cat_options["Doors"] else cat_options["Doors"][0],
        "Wheel": "Left wheel" if "Left wheel" in cat_options["Wheel"] else cat_options["Wheel"][0],
        "Color": "Silver" if "Silver" in cat_options["Color"] else cat_options["Color"][0],
        "Leather interior": "Yes",
    }
    for k, v in defaults.items():
        st.session_state.setdefault(f"num_{k}", v)
    st.session_state.setdefault("loaded_test_car", None)
    st.session_state.setdefault("show_prediction", False)


def load_random_car(test_df):
    row = test_df.sample(1).iloc[0]
    specs = parse_car_row(row)
    for k, v in specs.items():
        st.session_state[f"num_{k}"] = v

    car_model = str(row["Model"]).strip() if "Model" in row and pd.notna(row["Model"]) else ""
    st.session_state["loaded_test_car"] = {
        "specs": specs,
        "actual_price": float(row["Price"]),
        "label": f"{specs['Prod. year']} {specs['Manufacturer']} {car_model}".strip(),
    }
    st.session_state["show_prediction"] = True


available = {name: path for name, path in MODEL_FILES.items() if path.exists()}
if not PREPROCESSOR_PATH.exists() or not available:
    st.error("No trained numerical models or preprocessor found. Run the train.py scripts in models/numerical/ first.")
    st.stop()

preprocessor = load_joblib(PREPROCESSOR_PATH)
encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
cat_options = {
    col: sorted(str(v) for v in cats)
    for col, cats in zip(CATEGORICAL_COLUMNS, encoder.categories_)
}
init_defaults(cat_options)
test_df = load_test_split()

model_name = st.selectbox("Model", list(available))
tab_single, tab_batch = st.tabs(["Single Car Prediction", "Batch CSV Prediction"])

with tab_single:
    if test_df is not None and not test_df.empty:
        btn_col, info_col = st.columns([1, 3])
        with btn_col:
            st.button(
                "Load Random Test Car",
                on_click=load_random_car,
                args=(test_df,),
                use_container_width=True,
            )
        with info_col:
            st.caption(
                f"Samples a real unseen car from the held-out 15% test split ({len(test_df):,} cars) to compare actual vs predicted price."
            )

    with st.form("car_features_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            manufacturer = st.selectbox(
                "Manufacturer",
                options_with_current(cat_options["Manufacturer"], st.session_state["num_Manufacturer"]),
                key="num_Manufacturer",
            )
            category = st.selectbox(
                "Category",
                options_with_current(cat_options["Category"], st.session_state["num_Category"]),
                key="num_Category",
            )
            prod_year = st.number_input(
                "Production year", min_value=1900, max_value=2030, step=1, key="num_Prod. year"
            )
            mileage = st.number_input("Mileage (km)", min_value=0, step=1000, key="num_Mileage")
            levy_unknown = st.checkbox("Levy unknown ('-')", key="num_Levy_unknown")
            levy_val = st.number_input("Levy (ignored if unknown)", min_value=0, step=50, key="num_Levy")

        with col2:
            engine_volume = st.number_input(
                "Engine volume (L)", min_value=0.0, step=0.1, key="num_Engine volume"
            )
            cylinders = st.number_input("Cylinders", min_value=1, step=1, key="num_Cylinders")
            airbags = st.number_input("Airbags", min_value=0, step=1, key="num_Airbags")
            fuel_type = st.selectbox(
                "Fuel type",
                options_with_current(cat_options["Fuel type"], st.session_state["num_Fuel type"]),
                key="num_Fuel type",
            )
            gear_box = st.selectbox(
                "Gear box type",
                options_with_current(cat_options["Gear box type"], st.session_state["num_Gear box type"]),
                key="num_Gear box type",
            )

        with col3:
            drive_wheels = st.selectbox(
                "Drive wheels",
                options_with_current(cat_options["Drive wheels"], st.session_state["num_Drive wheels"]),
                key="num_Drive wheels",
            )
            doors = st.selectbox(
                "Doors",
                options_with_current(cat_options["Doors"], st.session_state["num_Doors"]),
                key="num_Doors",
            )
            wheel = st.selectbox(
                "Wheel",
                options_with_current(cat_options["Wheel"], st.session_state["num_Wheel"]),
                key="num_Wheel",
            )
            color = st.selectbox(
                "Color",
                options_with_current(cat_options["Color"], st.session_state["num_Color"]),
                key="num_Color",
            )
            leather = st.selectbox("Leather interior", ["Yes", "No"], key="num_Leather interior")

        submitted = st.form_submit_button("Predict Price", type="primary")
        if submitted:
            st.session_state["show_prediction"] = True

    if st.session_state["show_prediction"]:
        current_specs = {
            "Manufacturer": manufacturer,
            "Category": category,
            "Prod. year": int(prod_year),
            "Mileage": int(mileage),
            "Levy_unknown": bool(levy_unknown),
            "Levy": int(levy_val),
            "Engine volume": float(engine_volume),
            "Cylinders": int(cylinders),
            "Airbags": int(airbags),
            "Fuel type": fuel_type,
            "Gear box type": gear_box,
            "Drive wheels": drive_wheels,
            "Doors": doors,
            "Wheel": wheel,
            "Color": color,
            "Leather interior": leather,
        }

        row = pd.DataFrame([{
            "Prod. year": prod_year,
            "Cylinders": cylinders,
            "Airbags": airbags,
            "Levy": "-" if levy_unknown else levy_val,
            "Engine volume": engine_volume,
            "Mileage": f"{mileage} km",
            "Leather interior": leather,
            "Manufacturer": manufacturer,
            "Category": category,
            "Fuel type": fuel_type,
            "Gear box type": gear_box,
            "Drive wheels": drive_wheels,
            "Doors": doors,
            "Wheel": wheel,
            "Color": color,
        }])

        X, _ = clean_numerical_data(row)
        X_proc = preprocessor.transform(X)

        predictions = {
            name: max(float(load_joblib(path).predict(X_proc)[0]), 0.0)
            for name, path in available.items()
        }

        loaded = st.session_state.get("loaded_test_car")
        matches_test_car = loaded is not None and loaded["specs"] == current_specs

        if matches_test_car:
            actual = loaded["actual_price"]
            pred = predictions[model_name]
            diff = pred - actual
            pct_err = abs(diff) / actual * 100

            st.info(f"Loaded unseen test car: **{loaded['label']}**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Actual Price", f"${actual:,.2f}")
            m2.metric(f"Predicted ({model_name})", f"${pred:,.2f}", f"{diff:+,.2f}")
            m3.metric("Absolute Error", f"${abs(diff):,.2f}", f"{pct_err:.1f}%", delta_color="off")

            comp_rows = []
            for name, val in predictions.items():
                err = abs(val - actual)
                comp_rows.append({
                    "Model": name,
                    "Predicted Price ($)": round(val, 2),
                    "Actual Price ($)": round(actual, 2),
                    "Abs Error ($)": round(err, 2),
                    "Error (%)": f"{err / actual * 100:.1f}%",
                })
        else:
            st.metric(f"Predicted Price ({model_name})", f"${predictions[model_name]:,.2f}")
            comp_rows = [
                {"Model": name, "Predicted Price ($)": round(val, 2)}
                for name, val in predictions.items()
            ]

        st.subheader("Model Comparison")
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

with tab_batch:
    uploaded_csv = st.file_uploader("Upload a car dataset CSV", type=["csv"])
    if uploaded_csv is not None:
        df_in = pd.read_csv(uploaded_csv)
        missing_cols = [c for c in FEATURE_COLUMNS if c not in df_in.columns]
        if missing_cols:
            st.error(f"Missing required columns: {', '.join(missing_cols)}")
        else:
            X_batch, y_batch = clean_numerical_data(df_in)
            X_batch_proc = preprocessor.transform(X_batch)
            model = load_joblib(available[model_name])
            preds = np.maximum(model.predict(X_batch_proc), 0.0)

            out_df = df_in.copy()
            out_df[f"Predicted_Price ({model_name})"] = np.round(preds, 2)

            if y_batch is not None and y_batch.notna().any():
                mask = y_batch.notna() & (y_batch >= 1000) & (y_batch <= 1_000_000)
                if mask.any():
                    mae = mean_absolute_error(y_batch[mask], preds[mask])
                    rmse = float(np.sqrt(mean_squared_error(y_batch[mask], preds[mask])))
                    r2 = r2_score(y_batch[mask], preds[mask])
                    c1, c2, c3 = st.columns(3)
                    c1.metric("MAE", f"${mae:,.2f}")
                    c2.metric("RMSE", f"${rmse:,.2f}")
                    c3.metric("R²", f"{r2:.4f}")

            st.dataframe(out_df.head(50), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Predictions CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="numerical_predictions.csv",
                mime="text/csv",
            )