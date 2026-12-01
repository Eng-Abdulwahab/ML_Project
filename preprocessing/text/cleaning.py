
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import pandas as pd
from pathlib import Path


def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    words = text.split()
    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


def clean_dataset():

    ROOT = Path(__file__).resolve().parents[2]

    input_path = ROOT / "datasets" / "text" / "raw_dataset.csv"
    output_path = ROOT / "datasets" / "text" / "cleaned_dataset.csv"

   
    df = pd.read_csv(input_path)

    df = df.dropna(subset=["message", "label"])

    df = df.drop_duplicates(subset=["label", "message"])

    df["cleaned_message"] = df["message"].apply(clean_text)

    df = df[
        df["cleaned_message"].str.strip() != ""
    ]

    print("Missing cleaned messages:",
          df["cleaned_message"].isna().sum())

    print("Empty cleaned messages:",
          (df["cleaned_message"].str.strip() == "").sum())

    print("Final dataset shape:", df.shape)

    df.to_csv(output_path, index=False)

    print("Cleaned dataset saved successfully!")


if __name__ == "__main__":
    clean_dataset()
