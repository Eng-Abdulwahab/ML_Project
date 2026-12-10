from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "numerical" / "train.csv"
FIGURES_DIR = ROOT / "reports" / "figures"


def main():
    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("\nColumns:", list(df.columns))
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())

    prices = pd.to_numeric(df["Price"], errors="coerce")
    print("\nPrice summary (raw):")
    print(prices.describe())

    print(f"\nPrice < 1,000: {(prices < 1000).sum()}")
    print(f"Price > 1,000,000: {(prices > 1_000_000).sum()}")
    print("Levy '-' count:", (df["Levy"].astype(str) == "-").sum())

    valid_prices = prices[(prices >= 1000) & (prices <= 1_000_000)]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(valid_prices, bins=50, edgecolor="black")
    ax.set_title("Car Price Distribution (Filtered)")
    ax.set_xlabel("Price")
    ax.set_ylabel("Count")
    fig.tight_layout()

    out_path = FIGURES_DIR / "numerical_price_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("\nSaved price distribution plot:", out_path)


if __name__ == "__main__":
    main()