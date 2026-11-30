
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
data_path = ROOT / "datasets" / "text" / "raw_dataset.csv"
df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate messages:", df["message"].duplicated().sum())

conflicts = df.groupby("message")["label"].nunique()
print("Messages with conflicting labels:", (conflicts > 1).sum())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nClass percentages:")
print(df["label"].value_counts(normalize=True) * 100)

df["label"].value_counts().plot(
    kind="bar",
    title="Spam vs Ham Distribution",
    xlabel="Category",
    ylabel="Number of Messages"
)
plt.tight_layout()
plt.show()
df["message_length"] = df["message"].str.len()

print("\nMessage length statistics:")
print(df["message_length"].describe())

df["message_length"].hist(bins=30)
plt.title("SMS Message Length Distribution")
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
