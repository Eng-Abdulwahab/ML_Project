
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]

input_path = ROOT / "datasets" / "text" / "cleaned_dataset.csv"
df = pd.read_csv(input_path)
X = df["cleaned_message"]
y = df["label"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

output_dir = ROOT / "datasets" / "text" / "splits"
output_dir.mkdir(parents=True, exist_ok=True)

train_df = pd.DataFrame({
    "message": X_train,
    "label": y_train
})

val_df = pd.DataFrame({
    "message": X_val,
    "label": y_val
})

test_df = pd.DataFrame({
    "message": X_test,
    "label": y_test
})

train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "validation.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)
print("Data splitting completed!")

print("\nDataset sizes:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nClass distribution in each split:")
for name, dataset in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name}:")
    print(dataset["label"].value_counts(normalize=True) * 100)
