
from pathlib import Path
import hashlib
import zipfile

import pandas as pd

from tqdm import tqdm


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_dataset.csv"
)

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"

CONFIG_DIR = PROJECT_ROOT / "configs"

OUTPUT_FILE = (
    PROJECT_ROOT / "retinal_cloud_dataset.zip"
)


# --------------------------------------------------
# 2. Calculate file checksum
# --------------------------------------------------

def calculate_sha256(file_path):

    hasher = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


# --------------------------------------------------
# 3. Package dataset
# --------------------------------------------------

def main():

    print("=" * 60)
    print("CLOUD DATASET PACKAGING")
    print("=" * 60)

    df = pd.read_csv(DATASET_FILE)

    assert len(df) == 4362

    assert df["image_path"].is_unique

    assert df["sha256"].is_unique

    split_files = [
        SPLIT_DIR / "train.csv",
        SPLIT_DIR / "validation.csv",
        SPLIT_DIR / "test.csv"
    ]

    combined = pd.concat(
        [pd.read_csv(path) for path in split_files],
        ignore_index=True
    )

    assert len(combined) == len(df)

    assert combined["image_path"].is_unique

    assert set(combined["image_path"]) == set(
        df["image_path"]
    )

    print("Total dataset images:", len(df))

    print("Dataset split verification: PASSED")

    temporary_file = OUTPUT_FILE.with_suffix(
        ".zip.tmp"
    )

    # JPEG images are already compressed
    with zipfile.ZipFile(
        temporary_file,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True
    ) as archive:

        # Package retained retinal images
        for row in tqdm(
            df.itertuples(index=False),
            total=len(df),
            desc="Packaging retinal images"
        ):

            image_path = (
                PROJECT_ROOT / row.image_path
            ).resolve()

            relative_path = image_path.relative_to(
                PROJECT_ROOT
            )

            if not image_path.is_file():

                raise FileNotFoundError(
                    f"Missing image: {image_path}"
                )

            actual_hash = calculate_sha256(
                image_path
            )

            if actual_hash != row.sha256:

                raise ValueError(
                    f"Image checksum mismatch: {image_path}"
                )

            archive.write(
                image_path,
                arcname=relative_path.as_posix()
            )

        # Package fixed dataset manifests
        metadata_files = [

            DATASET_FILE,

            SPLIT_DIR / "train.csv",

            SPLIT_DIR / "validation.csv",

            SPLIT_DIR / "test.csv",

            SPLIT_DIR / "all_splits.csv",

            CONFIG_DIR / "class_mapping.json",

            CONFIG_DIR / "class_weights.json",

            CONFIG_DIR / "split_config.json"
        ]

        for file_path in metadata_files:

            archive.write(
                file_path,
                arcname=file_path.relative_to(
                    PROJECT_ROOT
                ).as_posix()
            )

    # --------------------------------------------------
    # 4. Verify archive integrity
    # --------------------------------------------------

    print("\nVerifying ZIP archive...")

    with zipfile.ZipFile(
        temporary_file,
        mode="r"
    ) as archive:

        corrupted_file = archive.testzip()

        if corrupted_file is not None:

            raise RuntimeError(
                f"Corrupted ZIP entry: {corrupted_file}"
            )

        entries = archive.namelist()

        image_count = sum(
            name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
            for name in entries
        )

        assert image_count == len(df)

        print("Archive image count:", image_count)

        print("Archive integrity: PASSED")

        print("Total archive entries:", len(entries))

    temporary_file.replace(OUTPUT_FILE)

    archive_size_mb = (
        OUTPUT_FILE.stat().st_size
        / (1024 ** 2)
    )

    archive_hash = calculate_sha256(OUTPUT_FILE)

    # --------------------------------------------------
    # 5. Final packaging summary
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print("CLOUD DATASET PACKAGING SUMMARY")

    print("=" * 60)

    print("Images packaged:", len(df))

    print("Training images: 3058")

    print("Validation images: 649")

    print("Testing images: 655")

    print(
        f"Archive size: {archive_size_mb:.2f} MB"
    )

    print("Archive SHA-256:", archive_hash)

    print("Archive location:", OUTPUT_FILE)

    print("\nDataset Packaging Successful!")

    print("Original dataset remains unchanged.")


if __name__ == "__main__":

    main()
