from pathlib import Path
import sys

import pandas as pd

from datasets import load_from_disk


sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT / "data" / "raw" / "vifactcheck"
)


def inspect_split(split_name, split_data):

    df = split_data.to_pandas()

    print("\n" + "=" * 60)
    print(f"SPLIT: {split_name.upper()}")
    print("=" * 60)

    print("\n[GENERAL INFORMATION]")

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n[COLUMN NAMES]")

    for column in df.columns:
        print("-", column)

    print("\n[DATA TYPES]")
    print(df.dtypes)

    print("\n[FEATURES]")
    print(split_data.features)

    print("\n[MISSING VALUES]")
    print(df.isnull().sum())

    print("\n[EMPTY TEXT VALUES]")

    for column in df.columns:

        if pd.api.types.is_string_dtype(df[column]):

            empty_count = (
                df[column]
                .fillna("")
                .astype(str)
                .str.strip()
                .eq("")
                .sum()
            )

            print(f"{column}: {empty_count}")

    print("\n[DUPLICATE ROWS]")

    try:
        print(df.duplicated().sum())
    except TypeError:
        print("Nested data requires separate duplicate checking.")

    print("\n[MEMORY USAGE]")

    memory_mb = (
        df.memory_usage(deep=True).sum()
        / 1024**2
    )

    print(f"{memory_mb:.2f} MB")

    print("\n[LABEL DISTRIBUTION]")

    for column in df.columns:

        if column.lower() in ["label", "labels"]:

            print(df[column].value_counts(dropna=False))

            print("\nPercentage:")

            print(
                df[column]
                .value_counts(
                    normalize=True,
                    dropna=False
                )
                .mul(100)
                .round(2)
            )

            feature = split_data.features[column]

            if hasattr(feature, "names"):

                print("\n[LABEL MAPPING]")

                for index, name in enumerate(feature.names):
                    print(f"{index}: {name}")

    print("\n[FIRST SAMPLE]")

    if not df.empty:

        for column, value in df.iloc[0].items():

            print(f"\n{column}:")
            print(str(value)[:1000])


def main():

    if not DATASET_DIR.exists():

        print("Dataset not found.")
        print("Run download_dataset.py first.")

        return

    dataset = load_from_disk(str(DATASET_DIR))

    print("=" * 60)
    print("VIFACTCHECK DATASET INSPECTION")
    print("=" * 60)

    print("\n[DATASET SUMMARY]")
    print(dataset)

    total_samples = sum(
        len(split) for split in dataset.values()
    )

    print("\nTotal samples:", total_samples)

    for split_name, split_data in dataset.items():

        inspect_split(split_name, split_data)

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()