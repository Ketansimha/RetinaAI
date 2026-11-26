
from pathlib import Path
from collections import Counter
import hashlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from tqdm import tqdm


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mendeley"
    / "Original Dataset"
)

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}


# --------------------------------------------------
# 2. Generate image hash
# --------------------------------------------------

def calculate_hash(image_path):
    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(65536), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 3. Audit dataset
# --------------------------------------------------

def audit_dataset():

    if not DATASET_PATH.is_dir():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    records = []
    corrupted_images = []
    duplicate_images = []
    seen_hashes = {}

    class_folders = sorted(
        folder
        for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    )

    print("=" * 60)
    print("RETINAL DISEASE DATASET AUDIT")
    print("=" * 60)

    print("Dataset:", DATASET_PATH)
    print("Detected Classes:", len(class_folders))

    for class_folder in class_folders:

        class_name = class_folder.name

        image_files = sorted(
            file
            for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower()
            in IMAGE_EXTENSIONS
        )

        print(
            f"\n{class_name}: "
            f"{len(image_files)} images"
        )

        for image_path in tqdm(
            image_files,
            desc=class_name
        ):

            relative_path = str(
                image_path.relative_to(PROJECT_ROOT)
            )

            try:

                # Validate image integrity
                with Image.open(image_path) as img:
                    img.verify()

                # Verify that image pixels can be decoded
                with Image.open(image_path) as img:
                    img.load()

                    width, height = img.size
                    color_mode = img.mode
                    image_format = img.format

                # Detect exact duplicate files
                image_hash = calculate_hash(
                    image_path
                )

                is_duplicate = (
                    image_hash in seen_hashes
                )

                if is_duplicate:

                    original = seen_hashes[image_hash]

                    duplicate_images.append({
                        "original": original["path"],
                        "duplicate": relative_path,
                        "original_class": original["class"],
                        "duplicate_class": class_name,
                        "cross_class": (
                            original["class"] != class_name
                        ),
                        "sha256": image_hash
                    })

                else:

                    seen_hashes[image_hash] = {
                        "path": relative_path,
                        "class": class_name
                    }

                records.append({
                    "image_path": relative_path,
                    "class_name": class_name,
                    "width": width,
                    "height": height,
                    "color_mode": color_mode,
                    "image_format": image_format,
                    "file_size_kb": round(
                        image_path.stat().st_size / 1024,
                        2
                    ),
                    "sha256": image_hash,
                    "is_duplicate": is_duplicate
                })

            except Exception as error:

                corrupted_images.append({
                    "image_path": relative_path,
                    "class_name": class_name,
                    "error": str(error)
                })

    return (
        records,
        corrupted_images,
        duplicate_images
    )


# --------------------------------------------------
# 4. Generate reports
# --------------------------------------------------

def generate_reports(
    records,
    corrupted_images,
    duplicate_images
):

    if not records:
        raise RuntimeError(
            "No readable images found."
        )

    df = pd.DataFrame(records)

    df.to_csv(
        METRICS_DIR / "dataset_audit.csv",
        index=False
    )

    corrupted_df = pd.DataFrame(
        corrupted_images,
        columns=[
            "image_path",
            "class_name",
            "error"
        ]
    )

    corrupted_df.to_csv(
        METRICS_DIR / "corrupted_images.csv",
        index=False
    )

    duplicate_df = pd.DataFrame(
        duplicate_images,
        columns=[
            "original",
            "duplicate",
            "original_class",
            "duplicate_class",
            "cross_class",
            "sha256"
        ]
    )

    duplicate_df.to_csv(
        METRICS_DIR / "duplicate_images.csv",
        index=False
    )

    class_counts = (
        df["class_name"]
        .value_counts()
        .rename_axis("class_name")
        .reset_index(name="image_count")
    )

    class_counts["percentage"] = (
        class_counts["image_count"]
        / len(df) * 100
    ).round(2)

    class_counts.to_csv(
        METRICS_DIR / "class_distribution.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("DATASET AUDIT SUMMARY")
    print("=" * 60)

    print(
        "Total Images Scanned:",
        len(records) + len(corrupted_images)
    )

    print("Readable Images:", len(df))
    print("Classes:", df["class_name"].nunique())
    print("Corrupted Images:", len(corrupted_images))
    print("Exact Duplicate Copies:", len(duplicate_images))
    print("Unique File Hashes:", df["sha256"].nunique())

    print(
        "Cross-Class Duplicate Copies:",
        sum(
            item["cross_class"]
            for item in duplicate_images
        )
    )

    print("\nClass Distribution:")
    print(class_counts.to_string(index=False))

    print("\nImage Resolution Statistics:")
    print(
        df[["width", "height"]]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nImage Formats:")
    print(Counter(df["image_format"]))

    print("\nColor Modes:")
    print(Counter(df["color_mode"]))

    imbalance_ratio = (
        class_counts["image_count"].max()
        / class_counts["image_count"].min()
    )

    print(
        "\nClass Imbalance Ratio:",
        f"{imbalance_ratio:.2f}:1"
    )

    # Class distribution graph
    plt.figure(figsize=(12, 7))

    ax = sns.barplot(
        data=class_counts,
        x="image_count",
        y="class_name",
        color="steelblue"
    )

    ax.bar_label(ax.containers[0], padding=4)

    plt.title(
        "Original Retinal Dataset Class Distribution",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Number of Images")
    plt.ylabel("Disease Category")

    plt.xlim(
        0,
        class_counts["image_count"].max() * 1.15
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nReports saved to:", METRICS_DIR)
    print("Graph saved to:", PLOTS_DIR)
    print("\nDataset Audit Completed Successfully!")


# --------------------------------------------------
# 5. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    records, corrupted, duplicates = audit_dataset()

    generate_reports(
        records,
        corrupted,
        duplicates
    )
