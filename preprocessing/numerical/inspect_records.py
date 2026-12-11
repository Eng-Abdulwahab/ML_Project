
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "datasets" / "numerical" / "train.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "inspection" / "numerical"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)



price = pd.to_numeric(df["Price"], errors="coerce")

levy = pd.to_numeric(
    df["Levy"].astype("string")
    .str.strip()
    .replace("-", pd.NA)
    .str.replace(",", "", regex=False),
    errors="coerce"
)

year = pd.to_numeric(df["Prod. year"], errors="coerce")

mileage = pd.to_numeric(
    df["Mileage"].astype("string")
    .str.replace(",", "", regex=False)
    .str.replace(r"\s*km\s*$", "", regex=True, case=False)
    .str.strip(),
    errors="coerce"
)

engine_volume = pd.to_numeric(
    df["Engine volume"].astype("string")
    .str.extract(r"(\d+(?:\.\d+)?)")[0],
    errors="coerce"
)

cylinders = pd.to_numeric(df["Cylinders"], errors="coerce")

airbags = pd.to_numeric(df["Airbags"], errors="coerce")


def inspect_records(title, records, columns, filename=None):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    if records.empty:
        print("No records found.")
        return

    print("Number of records:", len(records))

    print(records[columns].to_string(index=False))

    if filename:
        records.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )
        print("\nSaved to:", OUTPUT_DIR / filename)

basic_columns = [
    "ID",
    "Price",
    "Manufacturer",
    "Model",
    "Prod. year",
    "Mileage",
    "Engine volume"
]



mileage_data = df.copy()
mileage_data["_Mileage_numeric"] = mileage

print("\n========== MILEAGE SUMMARY ==========")
print(mileage.describe())

inspect_records(
    "HIGHEST 20 MILEAGE RECORDS",
    mileage_data.nlargest(20, "_Mileage_numeric"),
    ["ID", "Manufacturer", "Model",
     "Prod. year", "Mileage", "_Mileage_numeric"],
    "highest_mileage.csv"
)

inspect_records(
    "RECORDS WITH ZERO MILEAGE",
    mileage_data[mileage == 0],
    ["ID", "Manufacturer", "Model",
     "Prod. year", "Mileage"],
    "zero_mileage.csv"
)

inspect_records(
    "RECORDS WITH SUSPICIOUS MAXIMUM MILEAGE",
    mileage_data[mileage == 2147483647],
    ["ID", "Manufacturer", "Model",
     "Prod. year", "Mileage"],
    "maximum_mileage_sentinel.csv"
)


price_data = df.copy()
price_data["_Price_numeric"] = price

print("\n========== PRICE SUMMARY ==========")
print(price.describe())

inspect_records(
    "HIGHEST 20 PRICES",
    price_data.nlargest(20, "_Price_numeric"),
    ["ID", "Price", "Manufacturer",
     "Model", "Prod. year", "Engine volume"],
    "highest_prices.csv"
)

inspect_records(
    "LOWEST 20 PRICES",
    price_data.nsmallest(20, "_Price_numeric"),
    ["ID", "Price", "Manufacturer",
     "Model", "Prod. year"],
    "lowest_prices.csv"
)



engine_data = df.copy()
engine_data["_Engine_numeric"] = engine_volume

# ==================================================
# 7. INSPECT ENGINE VOLUME
# ==================================================

engine_data = df[
    [
        "ID",
        "Price",
        "Manufacturer",
        "Model",
        "Prod. year",
        "Fuel type",
        "Cylinders",
        "Engine volume"
    ]
].copy()

engine_data["Extracted_Engine_Volume"] = engine_volume

print("\n========== ENGINE VOLUME SUMMARY ==========")
print(engine_volume.describe())


# A. Zero engine volume
zero_engine = engine_data[
    engine_data["Extracted_Engine_Volume"] == 0
]

print("\n========== ZERO ENGINE VOLUME ==========")
print(zero_engine.to_string(index=False))

zero_engine.to_csv(
    OUTPUT_DIR / "zero_engine_volume.csv",
    index=False
)


# B. Engine volume equal to 20
engine_20 = engine_data[
    engine_data["Extracted_Engine_Volume"] == 20
]

print("\n========== ENGINE VOLUME = 20 ==========")
print(engine_20.to_string(index=False))

engine_20.to_csv(
    OUTPUT_DIR / "engine_volume_20.csv",
    index=False
)


# C. Large engine volumes (5.0 or above)
large_engines = engine_data[
    engine_data["Extracted_Engine_Volume"] >= 5
].sort_values(
    "Extracted_Engine_Volume",
    ascending=False
)

print("\n========== LARGE ENGINE VOLUMES ==========")
print("Number of records:", len(large_engines))
print(large_engines.to_string(index=False))

large_engines.to_csv(
    OUTPUT_DIR / "large_engine_volumes.csv",
    index=False
)


# D. Engine volume by fuel type
fuel_summary = (
    engine_data
    .groupby("Fuel type", dropna=False)
    .agg(
        Total_Cars=("ID", "count"),
        Zero_Engine_Volume=(
            "Extracted_Engine_Volume",
            lambda x: (x == 0).sum()
        ),
        Maximum_Engine_Volume=(
            "Extracted_Engine_Volume",
            "max"
        ),
        Median_Engine_Volume=(
            "Extracted_Engine_Volume",
            "median"
        )
    )
)

print("\n========== ENGINE VOLUME BY FUEL TYPE ==========")
print(fuel_summary)

fuel_summary.to_csv(
    OUTPUT_DIR / "engine_by_fuel_type.csv"
)

print("\n========== PRODUCTION YEAR SUMMARY ==========")
print(year.describe())

inspect_records(
    "OLDEST 20 CARS",
    year_data.nsmallest(20, "_Year_numeric"),
    ["ID", "Price", "Manufacturer",
     "Model", "Prod. year"],
    "oldest_cars.csv"
)


levy_data = df.copy()
levy_data["_Levy_numeric"] = levy

print("\n========== LEVY SUMMARY ==========")
print(levy.describe())

# Missing Levy records
missing_levy = df[levy.isna()].copy()

inspect_records(
    "SAMPLE OF RECORDS WITH MISSING LEVY",
    missing_levy.sample(
        n=min(30, len(missing_levy)),
        random_state=42
    ),
    ["ID", "Price", "Manufacturer",
     "Model", "Prod. year", "Engine volume", "Levy"],
    "missing_levy_sample.csv"
)

# Compare records with and without Levy
levy_status = pd.DataFrame({
    "Levy_Status": levy.notna().map({
        True: "Available",
        False: "Missing"
    }),
    "Price": price,
    "Prod_Year": year,
    "Mileage": mileage,
    "Engine_Volume": engine_volume
})

levy_comparison = (
    levy_status.groupby("Levy_Status")
    .agg({
        "Price": ["count", "median", "mean"],
        "Prod_Year": "median",
        "Mileage": "median",
        "Engine_Volume": "median"
    })
)

print("\nComparison: cars with and without Levy")
print(levy_comparison)

levy_comparison.to_csv(
    OUTPUT_DIR / "levy_missing_comparison.csv"
)

# Highest Levy values
inspect_records(
    "HIGHEST 20 LEVY VALUES",
    levy_data.nlargest(20, "_Levy_numeric"),
    ["ID", "Price", "Manufacturer",
     "Model", "Prod. year", "Levy", "_Levy_numeric"],
    "highest_levy.csv"
)

# Most common manufacturers among missing-Levy cars
print("\nTop manufacturers with missing Levy:")
print(missing_levy["Manufacturer"].value_counts().head(15))

duplicate_id_mask = df.duplicated(
    subset="ID",
    keep=False
)

duplicate_id_records = (
    df[duplicate_id_mask]
    .sort_values("ID")
    .copy()
)

comparison_columns = [
    column for column in df.columns if column != "ID"
]

duplicate_groups = duplicate_id_records.groupby("ID")[
    comparison_columns
].nunique(dropna=False)

conflicting_ids = duplicate_groups.index[
    duplicate_groups.gt(1).any(axis=1)
]

identical_ids = duplicate_groups.index[
    ~duplicate_groups.gt(1).any(axis=1)
]

print("\n========== DUPLICATE ID ANALYSIS ==========")

print("Rows belonging to repeated IDs:",
      len(duplicate_id_records))

print("Number of repeated IDs:",
      duplicate_id_records["ID"].nunique())

print("IDs with identical records:", len(identical_ids))
print("IDs with conflicting records:", len(conflicting_ids))

duplicate_id_records.to_csv(
    OUTPUT_DIR / "all_duplicate_id_records.csv",
    index=False
)

if len(conflicting_ids) > 0:

    conflicting_records = duplicate_id_records[
        duplicate_id_records["ID"].isin(conflicting_ids)
    ]

    inspect_records(
        "CONFLICTING DUPLICATE ID RECORDS",
        conflicting_records,
        list(df.columns),
        "conflicting_duplicate_ids.csv"
    )

else:
    print("No conflicting duplicate IDs found.")

numerical_features = {
    "Price": price,
    "Levy": levy,
    "Prod. year": year,
    "Engine volume": engine_volume,
    "Mileage": mileage,
    "Cylinders": cylinders,
    "Airbags": airbags
}

print("\n========== IQR OUTLIER CANDIDATES ==========")

outlier_summary = []

for column, values in numerical_features.items():

    valid_values = values.dropna()

    q1 = valid_values.quantile(0.25)
    q3 = valid_values.quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    mask = (
        (values < lower_limit) |
        (values > upper_limit)
    )

    outliers = df.loc[mask].copy()

    outliers.insert(
        1,
        "Inspected_Value",
        values.loc[mask].values
    )

    outlier_summary.append({
        "Feature": column,
        "Lower_Limit": lower_limit,
        "Upper_Limit": upper_limit,
        "Outlier_Count": int(mask.sum()),
        "Outlier_Percentage": mask.sum() / len(valid_values) * 100
    })

    filename = f"iqr_candidates_{column.replace(' ', '_')}.csv"

    outliers.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

outlier_summary = pd.DataFrame(outlier_summary)

print(outlier_summary.to_string(index=False))

outlier_summary.to_csv(
    OUTPUT_DIR / "iqr_outlier_summary.csv",
    index=False
)

print("\n========== INSPECTION COMPLETED ==========")

print("No original data was modified.")

print("Inspection reports saved in:")
print(OUTPUT_DIR)
