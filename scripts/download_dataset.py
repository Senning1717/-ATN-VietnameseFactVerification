from pathlib import Path
import json

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_DIR = RAW_DIR / "vifactcheck"

DATASET_NAME = "tranthaihoa/vifactcheck"


def download_dataset():

    print("=" * 60)
    print("DOWNLOAD VIFACTCHECK DATASET")
    print("=" * 60)

    dataset = load_dataset(DATASET_NAME)

    print("\n[DATASET INFORMATION]")
    print(dataset)

    return dataset


def save_dataset(dataset):

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    dataset.save_to_disk(str(DATASET_DIR))

    print("\n[DATASET SAVED]")
    print(DATASET_DIR)


def export_csv(dataset):

    for split_name, split_data in dataset.items():

        output_path = RAW_DIR / f"{split_name}.csv"

        split_data.to_csv(str(output_path))

        print(f"\nSplit: {split_name}")
        print(f"Samples: {len(split_data)}")
        print(f"Columns: {split_data.column_names}")
        print(f"Saved: {output_path}")


def save_metadata(dataset):

    metadata = {
        "dataset_name": DATASET_NAME,
        "total_samples": sum(
            len(split) for split in dataset.values()
        ),
        "splits": {}
    }

    for split_name, split_data in dataset.items():

        metadata["splits"][split_name] = {
            "samples": len(split_data),
            "columns": split_data.column_names,
            "features": split_data.features.to_dict()
        }

    output_path = RAW_DIR / "metadata.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n[METADATA SAVED]")
    print(output_path)

    print("\nTotal samples:", metadata["total_samples"])


def main():

    dataset = download_dataset()

    save_dataset(dataset)

    export_csv(dataset)

    save_metadata(dataset)

    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()