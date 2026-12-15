import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.images import clean_name
from preprocessing.images.preprocessing import preprocess_image
from preprocessing.images.feature_extraction import extract_features

MODELS_DIR = ROOT / "saved_models" / "images"
MODEL_FILES = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "KNN": MODELS_DIR / "knn_classifier.joblib",
    "K-Means": MODELS_DIR / "kmeans.joblib",
}

st.title("Fruit Image Classifier")


@st.cache_resource
def load_bundle(path):
    return joblib.load(path)


def predict(bundle, uploaded_file):
    image = preprocess_image(uploaded_file)
    features = extract_features(image[None, ...], method=bundle["feature_method"])
    model = bundle["model"]
    if "cluster_to_label" in bundle:
        cluster_id = int(model.predict(features)[0])
        label = clean_name(bundle["cluster_to_label"][cluster_id])
        return label, None, cluster_id

    probabilities = model.predict_proba(features)[0]
    scores = pd.Series(probabilities, index=[clean_name(c) for c in model.classes_])
    scores = scores.sort_values(ascending=False)
    return scores.index[0], scores, None


available = {name: path for name, path in MODEL_FILES.items() if path.exists()}
if not available:
    st.error("No trained image models found. Run the train.py scripts in models/images/ first.")
    st.stop()

model_name = st.selectbox("Model", list(available))
uploaded = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded is not None:
    left, right = st.columns(2)
    with left:
        st.image(Image.open(uploaded), caption="Uploaded image", use_container_width=True)
        uploaded.seek(0)

    prediction, scores, cluster_id = predict(
        load_bundle(available[model_name]), uploaded
    )

    with right:
        if cluster_id is not None:
            st.metric("Prediction", prediction)
            st.caption(f"Assigned to cluster {cluster_id}.")
            st.info("K-Means does not provide a class confidence score.")
        else:
            st.metric(
                "Prediction",
                prediction,
                f"{scores.iloc[0] * 100:.1f}% confidence",
            )
            if scores.iloc[0] < 0.6:
                st.warning("Low confidence: the model is not sure about this image.")
            st.bar_chart(scores)