
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"

AUDIT_FILE = METRICS_DIR / "dataset_audit.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Standardized class names
# --------------------------------------------------

CLASS_MAPPING = {
    "Central Serous Chorioretinopathy [Color Fundus]": "CSCR",
    "Diabetic Retinopathy": "Diabetic Retinopathy",
    "Disc Edema": "Disc Edema",
    "Glaucoma": "Glaucoma",
    "Healthy": "Healthy",
    "Macular Scar": "Macular Scar",
    "Myopia": "Myopia",
    "Retinal Detachment": "Retinal Detachment",
    "Retinitis Pigmentosa": "Retinitis Pigmentosa"
}

EXCLUDED_CLASSES = {"Pterygium"}


# --------------------------------------------------
# 3. Clean dataset
# --------------------------------------------------

def clean_dataset():

    df = pd.read_csv(AUDIT_FILE)

    print("=" * 60)
    print("RETINAL DATASET CLEANING")
    print("=" * 60)

    print("Original readable images:", len(df))

    # Identify hashes associated with multiple classes
    class_counts = (
        df.groupby("sha256")["class_name"]
        .nunique()
    )

    conflicting_hashes = set(
        class_counts[class_counts > 1].index
    )

    # Quarantine all conflicting images
    conflicting = df[
        df["sha256"].isin(conflicting_hashes)
    ].copy()

    conflicting["exclusion_reason"] = (
        "conflicting_class_labels"
    )

    remaining = df[
        ~df["sha256"].isin(conflicting_hashes)
    ].copy()

    print(
        "Conflicting groups:",
        len(conflicting_hashes)
    )

    print(
        "Conflicting images excluded:",
        len(conflicting)
    )

    # Remove redundant copies
    remaining = remaining.sort_values(
        "image_path"
    ).copy()

    duplicate_mask = remaining.duplicated(
        subset="sha256",
        keep="first"
    )

    redundant = remaining[
        duplicate_mask
    ].copy()

    redundant["exclusion_reason"] = (
        "same_class_duplicate"
    )

    remaining = remaining[
        ~duplicate_mask
    ].copy()

    print(
        "Redundant copies excluded:",
        len(redundant)
    )

    # Exclude unsuitable classes
    unsuitable = remaining[
        remaining["class_name"].isin(
            EXCLUDED_CLASSES
        )
    ].copy()

    unsuitable["exclusion_reason"] = (
        "excluded_image_modality"
    )

    cleaned = remaining[
        ~remaining["class_name"].isin(
            EXCLUDED_CLASSES
        )
    ].copy()

    print(
        "Pterygium images excluded:",
        len(unsuitable)
    )

    # Preserve original category names
    cleaned["original_class"] = (
        cleaned["class_name"]
    )

    # Standardize category names
    cleaned["class_name"] = (
        cleaned["class_name"].map(CLASS_MAPPING)
    )

    if cleaned["class_name"].isna().any():
        raise ValueError(
            "Unrecognized disease category."
        )

    # Create numerical class labels
    classes = sorted(
        cleaned["class_name"].unique()
    )

    class_to_idx = {
        name: index
        for index, name in enumerate(classes)
    }

    cleaned["label"] = (
        cleaned["class_name"]
        .map(class_to_idx)
    )

    # Make paths platform-independent
    cleaned["image_path"] = (
        cleaned["image_path"]
        .str.replace("\\", "/", regex=False)
    )

    # Retain required metadata
    cleaned = cleaned[
        [
            "image_path",
            "original_class",
            "class_name",
            "label",
            "width",
            "height",
            "sha256"
        ]
    ].reset_index(drop=True)

    # Record every excluded image
    excluded = pd.concat(
        [
            conflicting,
            redundant,
            unsuitable
        ],
        ignore_index=True
    )

    # Safety checks
    assert cleaned["sha256"].is_unique
    assert cleaned["image_path"].is_unique

    assert (
        len(cleaned) + len(excluded) == len(df)
    ), "Dataset accounting mismatch."

    assert (
        cleaned["label"].nunique() == len(classes)
    )

    return cleaned, excluded, class_to_idx


# --------------------------------------------------
# 4. Save cleaned dataset
# --------------------------------------------------

def save_reports(
    cleaned,
    excluded,
    class_to_idx
):

    cleaned.to_csv(
        PROCESSED_DIR / "cleaned_dataset.csv",
        index=False
    )

    excluded.to_csv(
        METRICS_DIR / "excluded_images.csv",
        index=False
    )

    # Save label mapping
    with open(
        CONFIG_DIR / "class_mapping.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            class_to_idx,
            file,
            indent=4
        )

    # Calculate cleaned distribution
    distribution = (
        cleaned.groupby(
            ["label", "class_name"]
        )
        .size()
        .reset_index(name="image_count")
        .sort_values("label")
    )

    distribution["percentage"] = (
        distribution["image_count"]
        / len(cleaned) * 100
    ).round(2)

    distribution.to_csv(
        METRICS_DIR / "cleaned_class_distribution.csv",
        index=False
    )

    # Generate visualization
    plot_data = distribution.sort_values(
        "image_count",
        ascending=False
    )

    plt.figure(figsize=(11, 7))

    ax = sns.barplot(
        data=plot_data,
        x="image_count",
        y="class_name",
        color="steelblue"
    )

    ax.bar_label(
        ax.containers[0],
        padding=4
    )

    plt.title(
        "Cleaned Retinal Dataset Class Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Number of Images")
    plt.ylabel("Disease Category")

    plt.xlim(
        0,
        plot_data["image_count"].max() * 1.15
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "cleaned_class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Print final summary
    print("\n" + "=" * 60)
    print("CLEANED DATASET SUMMARY")
    print("=" * 60)

    print("Final images:", len(cleaned))
    print("Excluded images:", len(excluded))
    print("Final classes:", len(class_to_idx))

    print("\nClass Mapping:")

    for name, label in class_to_idx.items():
        print(f"{label}: {name}")

    print("\nClass Distribution:")

    print(
        distribution.to_string(index=False)
    )

    print("\nExclusion Summary:")

    print(
        excluded["exclusion_reason"]
        .value_counts()
        .to_string()
    )

    imbalance_ratio = (
        distribution["image_count"].max()
        / distribution["image_count"].min()
    )

    print(
        "\nClass Imbalance Ratio:",
        f"{imbalance_ratio:.2f}:1"
    )

    print(
        "\nDataset manifest:",
        PROCESSED_DIR / "cleaned_dataset.csv"
    )

    print(
        "Class mapping:",
        CONFIG_DIR / "class_mapping.json"
    )

    print("\nDataset Cleaning Completed Successfully!")
    print("No original images were modified or deleted.")


# --------------------------------------------------
# 5. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    cleaned, excluded, class_mapping = clean_dataset()

    save_reports(
        cleaned,
        excluded,
        class_mapping
    )
