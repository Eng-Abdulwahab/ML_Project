import joblib
import streamlit as st


@st.cache_resource
def load_joblib(path):
    return joblib.load(path)