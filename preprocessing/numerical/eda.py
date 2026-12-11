
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "datasets" / "numerical" / "train.csv"

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "numerical"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

MISSING_TOKENS = {"-", "", "nan", "none", "null", "n/a", "na"}

numerical_columns = [
    "Price",
    "Levy",
    "Prod. year",
    "Engine volume",
    "Mileage",
    "Cylinders",
    "Airbags"
]

categorical_columns = [
    "Manufacturer",
    "Model",
    "Category",
    "Leather interior",
    "Fuel type",
    "Gear box type",
    "Drive wheels",
    "Doors",
    "Wheel",
    "Color"
]


df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nFirst five rows:")
print(df.head())

# Check that all expected columns exist
expected_columns = [
    "ID", *numerical_columns[1:], "Price", *categorical_columns
]

missing_columns = [
    column for column in expected_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing expected columns: {missing_columns}")


print("\n========== DATA QUALITY ==========")

# Count actual missing values
actual_missing = df.isnull().sum()

# Count placeholder values such as "-", "N/A", and empty strings
placeholder_counts = {}

for column in df.columns:
    values = df[column].astype("string").str.strip()

    placeholder_counts[column] = (
        values.str.lower().isin(MISSING_TOKENS).sum()
    )

missing_report = pd.DataFrame({
    "Actual_Missing": actual_missing,
    "Placeholders": pd.Series(placeholder_counts)
})

missing_report["Total_Missing"] = (
    missing_report["Actual_Missing"]
    + missing_report["Placeholders"]
)

print("\nMissing-value report:")
print(missing_report)

print("\nDuplicate rows:", df.duplicated().sum())

if "ID" in df.columns:
    print("Duplicate IDs:", df["ID"].duplicated().sum())

missing_report.to_csv(
    TABLES_DIR / "missing_values.csv"
)


eda_df = df.copy()

# Standardize categorical values and missing placeholders.
# This prevents "-" and empty strings from appearing as real categories.

for column in categorical_columns:

    values = eda_df[column].astype("string").str.strip()

    eda_df[column] = values.mask(
        values.str.lower().isin(MISSING_TOKENS)
    )


# Convert numerical-looking columns
def convert_to_numeric(column):

    values = eda_df[column].astype("string").str.strip()

    # Treat common placeholders as missing
    values = values.mask(
        values.str.lower().isin(MISSING_TOKENS)
    )

    # Remove thousands separators
    values = values.str.replace(",", "", regex=False)

    if column == "Mileage":

        # Remove the km unit
        values = values.str.replace(
            r"(?i)\s*km\s*$",
            "",
            regex=True
        )

    elif column == "Engine volume":

        # Extract the engine volume number.
        # Example: "2.0 Turbo" becomes "2.0"
        values = values.str.extract(
            r"(\d+(?:\.\d+)?)",
            expand=False
        )

    converted = pd.to_numeric(
        values,
        errors="coerce"
    )

    # Treat infinite values as invalid
    return converted.replace([np.inf, -np.inf], np.nan)


for column in numerical_columns:

    eda_df[column] = convert_to_numeric(column)



print("\n========== NUMERICAL CONVERSION CHECK ==========")

conversion_results = []

for column in numerical_columns:

    original_values = df[column].astype("string").str.strip()

    was_present = (
        original_values.notna()
        & ~original_values.str.lower().isin(MISSING_TOKENS)
    )

    failed_mask = (
        was_present
        & eda_df[column].isna()
    )

    failed_examples = (
        original_values[failed_mask]
        .drop_duplicates()
        .head(5)
        .tolist()
    )

    conversion_results.append({
        "Column": column,
        "Failed_Conversions": int(failed_mask.sum()),
        "Examples": ", ".join(failed_examples)
    })

conversion_report = pd.DataFrame(conversion_results)

print(conversion_report)

conversion_report.to_csv(
    TABLES_DIR / "numeric_conversion_issues.csv",
    index=False
)


print("\n========== NUMERICAL ANALYSIS ==========")

numeric_df = eda_df[numerical_columns]

print("\nNumerical summary:")
print(numeric_df.describe())

numeric_df.describe().to_csv(
    TABLES_DIR / "numerical_summary.csv"
)

# Check suspicious numerical values.
# These are reported, not automatically removed.

print("\n========== VALUE VALIDATION ==========")

validation_checks = {
    "Price <= 0": eda_df["Price"].le(0),
    "Levy < 0": eda_df["Levy"].lt(0),
    "Mileage < 0": eda_df["Mileage"].lt(0),
    "Engine volume <= 0": eda_df["Engine volume"].le(0),
    "Cylinders <= 0": eda_df["Cylinders"].le(0),
    "Airbags < 0": eda_df["Airbags"].lt(0)
}

for description, condition in validation_checks.items():

    count = int(condition.fillna(False).sum())

    print(f"{description}: {count} rows")



print("\n========== CATEGORICAL ANALYSIS ==========")

for column in categorical_columns:

    print(f"\n{column}:")

    print(
        eda_df[column]
        .value_counts()
        .head(10)
    )



# Logarithmic price axes require positive prices.
# We exclude only missing and non-positive prices from
# figures that use Price.

valid_price_mask = (
    eda_df["Price"].notna()
    & eda_df["Price"].gt(0)
)

price_df = eda_df.loc[valid_price_mask].copy()

print("\n========== PRICE DATA USED IN FIGURES ==========")

print("Total dataset rows:", len(eda_df))
print("Rows with positive, valid Price:", len(price_df))
print("Rows excluded from Price figures:", len(eda_df) - len(price_df))


prices = price_df["Price"].dropna()

if not prices.empty:

    plt.figure(figsize=(9, 5))

    # Log-spaced bins make a highly skewed price distribution
    # easier to inspect without deleting expensive cars.
    if prices.min() < prices.max():

        bins = np.geomspace(
            prices.min(),
            prices.max(),
            41
        )

    else:
        bins = 10

    sns.histplot(
        prices,
        bins=bins
    )

    plt.xscale("log")

    plt.title("Car Price Distribution")
    plt.xlabel("Price (logarithmic scale)")
    plt.ylabel("Number of Cars")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "price_distribution.png"
    )

    plt.close()


features_to_plot = [
    "Levy",
    "Prod. year",
    "Engine volume",
    "Mileage",
    "Cylinders",
    "Airbags"
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9)
)

axes = axes.flatten()

for i, column in enumerate(features_to_plot):

    values = eda_df[column].dropna()

    if not values.empty:

        sns.histplot(
            values,
            bins=30,
            ax=axes[i]
        )

    else:

        axes[i].text(
            0.5, 0.5,
            "No valid data",
            ha="center",
            va="center"
        )

    axes[i].set_title(column)
    axes[i].set_xlabel(column)
    axes[i].set_ylabel("Frequency")

plt.suptitle("Numerical Feature Distributions")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "feature_distributions.png"
)

plt.close()




correlation = price_df[numerical_columns].corr(
    method="spearman"
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Spearman Correlation Between Numerical Features")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "correlation_heatmap.png"
)

plt.close()

features_vs_price = [
    "Levy",
    "Prod. year",
    "Engine volume",
    "Mileage",
    "Cylinders",
    "Airbags"
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

axes = axes.flatten()

for i, column in enumerate(features_vs_price):

    plot_data = price_df[[column, "Price"]].dropna()

    if not plot_data.empty:

        sns.scatterplot(
            data=plot_data,
            x=column,
            y="Price",
            alpha=0.35,
            s=18,
            ax=axes[i]
        )

        # Show the full positive price range without
        # letting extreme prices flatten the plot.
        axes[i].set_yscale("log")

    else:

        axes[i].text(
            0.5, 0.5,
            "No valid data",
            ha="center",
            va="center"
        )

    axes[i].set_title(f"{column} vs Price")
    axes[i].set_ylabel("Price (logarithmic scale)")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "numerical_features_vs_price.png"
)

plt.close()

for column in categorical_columns:

    plot_data = price_df[[column, "Price"]].dropna()

    if plot_data.empty:

        print(f"No valid data to plot for {column}")
        continue

    top_categories = (
        plot_data[column]
        .value_counts()
        .head(10)
        .index
        .tolist()
    )

    plot_data = plot_data[
        plot_data[column].isin(top_categories)
    ]

    plt.figure(figsize=(11, 6))

    sns.boxplot(
        data=plot_data,
        x=column,
        y="Price",
        order=top_categories
    )

    # Log scale helps display price differences
    # when the dataset contains very expensive cars.
    plt.yscale("log")

    plt.title(f"Price by {column}")
    plt.xlabel(column)
    plt.ylabel("Price (logarithmic scale)")

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    filename = (
        column.lower()
        .replace(" ", "_")
        .replace(".", "")
    )

    plt.savefig(
        FIGURES_DIR / f"price_by_{filename}.png"
    )

    plt.close()


print("\n========== EDA COMPLETED ==========")

print("Figures saved in:", FIGURES_DIR)
print("Tables saved in:", TABLES_DIR)
