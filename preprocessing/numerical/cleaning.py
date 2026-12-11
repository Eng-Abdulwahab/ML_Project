
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "datasets" / "numerical"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

TRAIN_OUTPUT = DATA_DIR / "cleaned_train.csv"
TEST_OUTPUT = DATA_DIR / "cleaned_test.csv"

REPORT_DIR = PROJECT_ROOT / "reports" / "cleaning" / "numerical"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

LOW_PRICE_LIMIT = 100

SUSPICIOUS_OPEL_ID = "45812886"

MILEAGE_SENTINEL = 2147483647

# Only these two inspected Hyundai Sonata records
# are corrected from 20 to 2.0.
ENGINE_CORRECTIONS = {
    "45803214": 2.0,
    "45732659": 2.0,
}


REQUIRED_COLUMNS = [
    "ID",
    "Levy",
    "Manufacturer",
    "Model",
    "Prod. year",
    "Category",
    "Leather interior",
    "Fuel type",
    "Engine volume",
    "Mileage",
    "Cylinders",
    "Gear box type",
    "Drive wheels",
    "Doors",
    "Wheel",
    "Color",
    "Airbags",
]

NUMERICAL_COLUMNS = [
    "Price",
    "Levy",
    "Prod. year",
    "Engine volume",
    "Mileage",
    "Cylinders",
    "Airbags",
]



def normalize_id(series):
    """
    Convert IDs to consistent strings for comparison.
    """
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def save_report(df, filename):
    """
    Save a cleaning report.
    """
    df.to_csv(
        REPORT_DIR / filename,
        index=False
    )


def validate_columns(df, dataset_name):
    """
    Check that the required feature columns exist.
    Price is required only in training data.
    """

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if dataset_name == "train" and "Price" not in df.columns:
        missing.append("Price")

    if missing:
        raise ValueError(
            f"Missing columns in {dataset_name}: {missing}"
        )



def clean_features(df, dataset_name):

    data = df.copy()

    validate_columns(data, dataset_name)

    print(f"\n========== CLEANING {dataset_name.upper()} FEATURES ==========")

    # --------------------------------------------------------
    # A. STANDARDIZE CATEGORICAL TEXT
    # --------------------------------------------------------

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
        "Color",
    ]

    for col in categorical_columns:

        data[col] = (
            data[col]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .replace("", pd.NA)
        )

    # Standardize manufacturer names.
    data["Manufacturer"] = data["Manufacturer"].str.upper()

    # Standardize Leather interior.
    data["Leather interior"] = (
        data["Leather interior"]
        .str.casefold()
        .replace({
            "yes": "Yes",
            "no": "No",
        })
    )

    # Correct the probable Excel date conversion.
    data["Doors"] = data["Doors"].replace({
        "04-May": "4-5",
        "02-Mar": "2-3",
    })

    levy_text = (
        data["Levy"]
        .astype("string")
        .str.strip()
        .replace({
            "-": pd.NA,
            "": pd.NA,
        })
        .str.replace(",", "", regex=False)
    )

    data["Levy"] = pd.to_numeric(
        levy_text,
        errors="coerce"
    )

    data["Levy_missing"] = (
        data["Levy"]
        .isna()
        .astype("int8")
    )



    mileage_text = (
        data["Mileage"]
        .astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace(
            r"\s*km\s*$",
            "",
            regex=True,
            case=False
        )
    )

    data["Mileage"] = pd.to_numeric(
        mileage_text,
        errors="coerce"
    )

    sentinel_mask = data["Mileage"].eq(MILEAGE_SENTINEL)
    zero_mask = data["Mileage"].eq(0)
    negative_mask = data["Mileage"].lt(0)

    invalid_mileage_mask = (
        sentinel_mask |
        zero_mask |
        negative_mask
    )

    mileage_report = data.loc[
        invalid_mileage_mask,
        ["ID", "Manufacturer", "Model", "Mileage"]
    ].copy()

    mileage_report["Reason"] = ""

    mileage_report.loc[
        sentinel_mask.loc[invalid_mileage_mask],
        "Reason"
    ] = "Suspicious maximum integer value"

    mileage_report.loc[
        zero_mask.loc[invalid_mileage_mask],
        "Reason"
    ] = "Zero mileage treated as missing"

    mileage_report.loc[
        negative_mask.loc[invalid_mileage_mask],
        "Reason"
    ] = "Negative mileage"

    save_report(
        mileage_report,
        f"{dataset_name}_mileage_marked_missing.csv"
    )

    data.loc[invalid_mileage_mask, "Mileage"] = np.nan

    data["Mileage_missing"] = (
        data["Mileage"]
        .isna()
        .astype("int8")
    )

    engine_text = (
        data["Engine volume"]
        .astype("string")
        .str.strip()
    )

    # Preserve Turbo information.
    data["Turbo"] = (
        engine_text
        .str.contains(
            r"\bturbo\b",
            case=False,
            na=False
        )
        .astype("int8")
    )

    # Extract the numerical engine volume.
    engine_numbers = engine_text.str.extract(
        r"(\d+(?:\.\d+)?)"
    )[0]

    data["Engine volume"] = pd.to_numeric(
        engine_numbers,
        errors="coerce"
    )

    # Correct only the two records we inspected.
    id_values = normalize_id(data["ID"])

    corrections = []

    for target_id, corrected_value in ENGINE_CORRECTIONS.items():

        mask = id_values.eq(target_id).fillna(False)

        if mask.sum() == 0:
            continue

        if mask.sum() != 1:
            raise ValueError(
                f"Unexpected number of records for ID {target_id}"
            )

        row = data.loc[mask].iloc[0]

        expected = (
            str(row["Manufacturer"]).upper() == "HYUNDAI"
            and str(row["Model"]).strip().casefold() == "sonata"
            and str(row["Fuel type"]).strip().casefold() == "lpg"
            and pd.to_numeric(row["Prod. year"], errors="coerce") == 2014
            and pd.to_numeric(row["Cylinders"], errors="coerce") == 4
            and row["Engine volume"] == 20
        )

        if not expected:
            raise ValueError(
                f"Record {target_id} does not match the "
                "inspected Hyundai Sonata record."
            )

        original_value = row["Engine volume"]

        data.loc[mask, "Engine volume"] = corrected_value

        corrections.append({
            "ID": target_id,
            "Original_Value": original_value,
            "Corrected_Value": corrected_value,
        })

    save_report(
        pd.DataFrame(corrections),
        f"{dataset_name}_engine_corrections.csv"
    )

    # Zero and negative engine volumes are invalid
    # according to our inspection.
    zero_engine_mask = data["Engine volume"].eq(0)
    negative_engine_mask = data["Engine volume"].lt(0)

    invalid_engine_mask = (
        zero_engine_mask |
        negative_engine_mask
    )

    engine_report = data.loc[
        invalid_engine_mask,
        ["ID", "Manufacturer", "Model", "Fuel type", "Engine volume"]
    ].copy()

    save_report(
        engine_report,
        f"{dataset_name}_engine_marked_missing.csv"
    )

    data.loc[invalid_engine_mask, "Engine volume"] = np.nan

    data["Engine_volume_missing"] = (
        data["Engine volume"]
        .isna()
        .astype("int8")
    )


    for col in [
        "Price",
        "Prod. year",
        "Cylinders",
        "Airbags",
    ]:

        if col in data.columns:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    return data



def clean_training_data(df):

    original_rows = len(df)

    data = clean_features(df, "train")

    id_values = normalize_id(data["ID"])

    duplicate_mask = (
        id_values.notna()
        & id_values.duplicated(keep=False)
    )

    duplicate_groups = data.loc[duplicate_mask].copy()

    if not duplicate_groups.empty:

        comparison_columns = [
            col for col in data.columns
            if col not in ["ID"]
        ]

        differences = (
            duplicate_groups
            .assign(_ID_key=id_values.loc[duplicate_mask])
            .groupby("_ID_key")[comparison_columns]
            .nunique(dropna=False)
        )

        conflicting_ids = differences.index[
            differences.gt(1).any(axis=1)
        ]

        if len(conflicting_ids) > 0:

            conflict_report = duplicate_groups.loc[
                id_values.loc[duplicate_mask].isin(conflicting_ids)
            ]

            save_report(
                conflict_report,
                "train_conflicting_duplicate_ids.csv"
            )

            raise ValueError(
                "Conflicting duplicate IDs found. "
                "Check train_conflicting_duplicate_ids.csv."
            )

    duplicate_remove_mask = (
        id_values.notna()
        & id_values.duplicated(keep="first")
    )

    removed_duplicates = data.loc[
        duplicate_remove_mask
    ].copy()

    save_report(
        removed_duplicates,
        "train_removed_duplicates.csv"
    )

    data = data.loc[
        ~duplicate_remove_mask
    ].copy()

    print("\nDuplicate training rows removed:",
          len(removed_duplicates))


    missing_price_mask = data["Price"].isna()

    low_price_mask = (
        data["Price"].notna()
        & (data["Price"] <= LOW_PRICE_LIMIT)
    )

    opel_mask = (
        normalize_id(data["ID"])
        .eq(SUSPICIOUS_OPEL_ID)
        .fillna(False)
    )

    remove_mask = (
        missing_price_mask
        | low_price_mask
        | opel_mask
    )

    removed_price_records = data.loc[
        remove_mask
    ].copy()

    removed_price_records["Removal_Reason"] = ""

    removed_price_records.loc[
        missing_price_mask.loc[remove_mask],
        "Removal_Reason"
    ] = "Missing or invalid target Price"

    removed_price_records.loc[
        low_price_mask.loc[remove_mask],
        "Removal_Reason"
    ] = f"Price <= {LOW_PRICE_LIMIT}"

    removed_price_records.loc[
        opel_mask.loc[remove_mask],
        "Removal_Reason"
    ] = "Specifically identified suspicious Opel Combo"

    save_report(
        removed_price_records,
        "train_removed_invalid_prices.csv"
    )

    data = data.loc[
        ~remove_mask
    ].copy()

    print("Invalid target records removed:",
          len(removed_price_records))


    data = data.reset_index(drop=True)

    print("\n========== TRAINING CLEANING SUMMARY ==========")

    print("Original rows:", original_rows)
    print("Final rows:", len(data))
    print("Rows removed:", original_rows - len(data))

    return data


def clean_test_data(df):

    original_rows = len(df)

    data = clean_features(df, "test")

    # Do not delete test rows.
    # They must remain aligned with the prediction output.

    duplicate_ids = normalize_id(data["ID"]).duplicated(
        keep=False
    )

    duplicate_test_records = data.loc[
        duplicate_ids
    ].copy()

    if not duplicate_test_records.empty:

        save_report(
            duplicate_test_records,
            "test_repeated_ids_review.csv"
        )

    data = data.reset_index(drop=True)

    print("\n========== TEST CLEANING SUMMARY ==========")

    print("Original rows:", original_rows)
    print("Final rows:", len(data))

    if original_rows != len(data):
        raise RuntimeError(
            "Test row count changed unexpectedly."
        )

    return data


def save_missing_report(df, filename):

    report = pd.DataFrame({
        "Column": df.columns,
        "Missing_Count": df.isna().sum().values,
        "Missing_Percentage": (
            df.isna().mean().values * 100
        ),
    })

    save_report(report, filename)


def main():

    print("Loading original datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("\nOriginal training shape:", train_df.shape)
    print("Original test shape:", test_df.shape)

    # Clean the two datasets independently.
    cleaned_train = clean_training_data(train_df)
    cleaned_test = clean_test_data(test_df)

    # Save cleaned datasets.
    cleaned_train.to_csv(
        TRAIN_OUTPUT,
        index=False
    )

    cleaned_test.to_csv(
        TEST_OUTPUT,
        index=False
    )

    # Save missing-value reports.
    save_missing_report(
        cleaned_train,
        "train_final_missing_values.csv"
    )

    save_missing_report(
        cleaned_test,
        "test_final_missing_values.csv"
    )

    # Save overall summary.
    summary = pd.DataFrame([
        {
            "Dataset": "Train",
            "Original_Rows": len(train_df),
            "Final_Rows": len(cleaned_train),
            "Original_Columns": len(train_df.columns),
            "Final_Columns": len(cleaned_train.columns),
        },
        {
            "Dataset": "Test",
            "Original_Rows": len(test_df),
            "Final_Rows": len(cleaned_test),
            "Original_Columns": len(test_df.columns),
            "Final_Columns": len(cleaned_test.columns),
        },
    ])

    save_report(summary, "overall_cleaning_summary.csv")

    print("\n========== CLEANING COMPLETED ==========")

    print("\nCleaned training shape:", cleaned_train.shape)
    print("Cleaned test shape:", cleaned_test.shape)

    print("\nTraining saved to:")
    print(TRAIN_OUTPUT)

    print("\nTest saved to:")
    print(TEST_OUTPUT)

    print("\nReports saved to:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()
