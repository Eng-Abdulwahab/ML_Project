import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.utils import load_joblib
from preprocessing.text.cleaning import clean_text

MODELS_DIR = ROOT / "saved_models" / "text"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"

MODEL_FILES = {
    "Linear SVM": MODELS_DIR / "linear_svm.joblib",
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
}

st.title("SMS Spam Detector")

available = {name: path for name, path in MODEL_FILES.items() if path.exists()}
if not VECTORIZER_PATH.exists() or not available:
    st.error("Run the text preprocessing and training scripts first.")
    st.stop()

vectorizer = load_joblib(VECTORIZER_PATH)
model_name = st.selectbox("Model", list(available))
message = st.text_area("Enter an SMS message", height=120, placeholder="Type or paste a message here...")

if st.button("Classify Message", type="primary"):
    cleaned = clean_text(message)
    if not cleaned:
        st.warning("Please enter a message with valid English words.")
    else:
        X = vectorizer.transform([cleaned])
        model = load_joblib(available[model_name])
        prediction = str(model.predict(X)[0]).lower()

        if prediction == "spam":
            st.error("Prediction: SPAM")
        else:
            st.success("Prediction: HAM (Not Spam)")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            scores = pd.Series(probs, index=[str(c).upper() for c in model.classes_])
            st.metric("Confidence", f"{scores.max() * 100:.1f}%")
            st.bar_chart(scores)