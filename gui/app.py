import streamlit as st

st.set_page_config(page_title="ML Project", layout="wide")
st.title("ML Project")
st.write("Choose a module from the sidebar to test the trained models:")

st.markdown(
    """
- **Images**: Fruit image classification (Logistic Regression, KNN)
- **Numerical**: Car price prediction (KNN Regressor, Linear Regression, Ridge Regression)
- **Text**: SMS spam detection (Linear SVM, Logistic Regression)
"""
)