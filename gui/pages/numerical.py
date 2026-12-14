import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.utils import load_joblib

PREPROCESSOR_PATH = ROOT / "datasets" / "numerical" / "processed" / "preprocessor.joblib"
MODELS_DIR = ROOT / "saved_models" / "numerical"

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

MODEL_FILES = {
    "KNN Regressor": MODELS_DIR / "knn_regressor.joblib",
    "Linear Regression": MODELS_DIR / "linear_regression.joblib",
}

st.title("Car Price Predictor")

available = {name: path for name, path in MODEL_FILES.items() if path.exists()}
if not PREPROCESSOR_PATH.exists() or not available:
    st.error("Run the numerical preprocessing and training scripts first.")
    st.stop()

preprocessor = load_joblib(PREPROCESSOR_PATH)
encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
cat_options = {
    col: sorted(str(v) for v in cats)
    for col, cats in zip(CATEGORICAL_COLUMNS, encoder.categories_)
}

model_name = st.selectbox("Model", list(available))

with st.form("car_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        manufacturer = st.selectbox("Manufacturer", cat_options["Manufacturer"])
        car_model = st.selectbox("Model", cat_options["Model"])
        category = st.selectbox("Category", cat_options["Category"])
        prod_year = st.number_input("Production year", min_value=1900, max_value=2030, value=2018, step=1)
        mileage = st.number_input("Mileage (km, 0 = unknown)", min_value=0, value=85000, step=1000)
        levy = st.number_input("Levy (0 = unknown)", min_value=0, value=779, step=50)
    with c2:
        engine_volume = st.number_input("Engine volume (L, 0 = unknown)", min_value=0.0, value=2.0, step=0.1)
        turbo = st.checkbox("Turbo")
        cylinders = st.number_input("Cylinders", min_value=1, value=4, step=1)
        airbags = st.number_input("Airbags", min_value=0, value=8, step=1)
        fuel_type = st.selectbox("Fuel type", cat_options["Fuel type"])
        gear_box = st.selectbox("Gear box type", cat_options["Gear box type"])
    with c3:
        drive_wheels = st.selectbox("Drive wheels", cat_options["Drive wheels"])
        doors = st.selectbox("Doors", cat_options["Doors"])
        wheel = st.selectbox("Wheel", cat_options["Wheel"])
        color = st.selectbox("Color", cat_options["Color"])
        leather = st.selectbox("Leather interior", ["Yes", "No"])

    submitted = st.form_submit_button("Predict Price")

if submitted:
    row = pd.DataFrame([{
        "Prod. year": prod_year,
        "Cylinders": cylinders,
        "Airbags": airbags,
        "Levy": np.nan if levy == 0 else levy,
        "Engine volume": np.nan if engine_volume == 0 else engine_volume,
        "Mileage": np.nan if mileage == 0 else mileage,
        "Leather interior": 1 if leather == "Yes" else 0,
        "Turbo": int(turbo),
        "Levy_missing": int(levy == 0),
        "Mileage_missing": int(mileage == 0),
        "Engine_volume_missing": int(engine_volume == 0),
        "Manufacturer": manufacturer,
        "Model": car_model,
        "Category": category,
        "Fuel type": fuel_type,
        "Gear box type": gear_box,
        "Drive wheels": drive_wheels,
        "Doors": doors,
        "Wheel": wheel,
        "Color": color,
    }])

    X_proc = preprocessor.transform(row)
    model = load_joblib(available[model_name])
    price = max(float(model.predict(X_proc)[0]), 0.0)
    st.metric(f"Predicted Price ({model_name})", f"${price:,.2f}")