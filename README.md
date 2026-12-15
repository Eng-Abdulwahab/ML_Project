# ML Project

This project includes Streamlit pages for image classification, numerical
prediction, and text classification.

## Install

From the project root, create and activate a virtual environment in
PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Launch the GUI

From the project root, with the virtual environment activated, run:

```powershell
python -m streamlit run gui/app.py
```

Streamlit will print a local URL to open in your browser. The GUI uses the
pre-trained models in `saved_models/`; training the models is not required to
launch it.
