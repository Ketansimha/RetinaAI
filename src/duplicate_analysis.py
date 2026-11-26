
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

AUDIT_FILE = METRICS_DIR / "dataset_audit.csv"


# --------------------------------------------------
# 2. Load existing audit report
# --------------------------------------------------

df = pd.read_csv(AUDIT_FILE)

print("=" * 60)
print("DUPLICATE IMAGE ANALYSIS")
print("=" * 60)

print("Total readable images:", len(df))


# --------------------------------------------------
# 3. Analyze duplicate groups
# --------------------------------------------------

groups = (
    df.groupby("sha256")
    .agg(
        image_count=("image_path", "size"),
        class_count=("class_name", "nunique"),
        classes=(
            "class_name",
            lambda x: " | ".join(sorted(set(x)))
        )
    )
    .reset_index()
)

duplicate_groups = groups[
    groups["image_count"] > 1
].copy()

same_class_groups = duplicate_groups[
    duplicate_groups["class_count"] == 1
].copy()

cross_class_groups = duplicate_groups[
    duplicate_groups["class_count"] > 1
].copy()


# --------------------------------------------------
# 4. Identify conflicting images
# --------------------------------------------------

conflicting_hashes = set(
    cross_class_groups["sha256"]
)

conflicting_images = df[
    df["sha256"].isin(conflicting_hashes)
].copy()

conflict_distribution = (
    conflicting_images["class_name"]
    .value_counts()
    .rename_axis("class_name")
    .reset_index(name="conflicting_images")
)


# --------------------------------------------------
# 5. Simulate safe cleaning
# --------------------------------------------------

# Exclude all images with conflicting labels
non_conflicting = df[
    ~df["sha256"].isin(conflicting_hashes)
].copy()

# Keep one copy of each remaining image
unique_images = (
    non_conflicting
    .sort_values("image_path")
    .drop_duplicates(
        subset="sha256",
        keep="first"
    )
    .copy()
)

# Proposed exclusion of Pterygium
proposed_dataset = unique_images[
    unique_images["class_name"] != "Pterygium"
].copy()


# --------------------------------------------------
# 6. Compare class distributions
# --------------------------------------------------

original_counts = (
    df["class_name"]
    .value_counts()
    .rename("original_images")
)

cleaned_counts = (
    unique_images["class_name"]
    .value_counts()
    .rename("after_duplicate_cleaning")
)

proposed_counts = (
    proposed_dataset["class_name"]
    .value_counts()
    .rename("after_pterygium_exclusion")
)

comparison = pd.concat(
    [
        original_counts,
        cleaned_counts,
        proposed_counts
    ],
    axis=1
).fillna(0).astype(int)

comparison["removed_images"] = (
    comparison["original_images"]
    - comparison["after_pterygium_exclusion"]
)

comparison["retained_percentage"] = (
    comparison["after_pterygium_exclusion"]
    / comparison["original_images"]
    * 100
).round(2)

comparison.index.name = "class_name"

comparison = comparison.sort_values(
    "original_images",
    ascending=False
)


# --------------------------------------------------
# 7. Save analysis reports
# --------------------------------------------------

duplicate_groups.to_csv(
    METRICS_DIR / "duplicate_groups.csv",
    index=False
)

cross_class_groups.to_csv(
    METRICS_DIR / "cross_class_duplicate_groups.csv",
    index=False
)

conflicting_images.to_csv(
    METRICS_DIR / "conflicting_images.csv",
    index=False
)

conflict_distribution.to_csv(
    METRICS_DIR / "conflict_distribution.csv",
    index=False
)

comparison.to_csv(
    METRICS_DIR / "cleaning_impact.csv"
)


# --------------------------------------------------
# 8. Print summary
# --------------------------------------------------

print("\nDUPLICATE GROUP SUMMARY")
print("-" * 60)

print("Unique hashes:", len(groups))

print(
    "Total duplicate groups:",
    len(duplicate_groups)
)

print(
    "Same-class duplicate groups:",
    len(same_class_groups)
)

print(
    "Cross-class duplicate groups:",
    len(cross_class_groups)
)

print(
    "Images in conflicting groups:",
    len(conflicting_images)
)

print(
    "Same-class redundant copies removed:",
    len(non_conflicting) - len(unique_images)
)

print("\nCONFLICTING CLASS COMBINATIONS")
print("-" * 60)

print(
    cross_class_groups["classes"]
    .value_counts()
    .to_string()
)

print("\nCONFLICTING IMAGES BY CLASS")
print("-" * 60)

print(
    conflict_distribution.to_string(index=False)
)

print("\nPROPOSED CLEANING IMPACT")
print("-" * 60)

print(comparison.to_string())

print("\nOriginal images:", len(df))

print(
    "After duplicate cleaning:",
    len(unique_images)
)

print(
    "After proposed Pterygium exclusion:",
    len(proposed_dataset)
)

print(
    "Remaining categories:",
    proposed_dataset["class_name"].nunique()
)


# --------------------------------------------------
# 9. Generate comparison graph
# --------------------------------------------------

plot_data = (
    comparison[
        [
            "original_images",
            "after_duplicate_cleaning",
            "after_pterygium_exclusion"
        ]
    ]
    .reset_index()
    .melt(
        id_vars="class_name",
        var_name="dataset_stage",
        value_name="image_count"
    )
)

plt.figure(figsize=(13, 8))

sns.barplot(
    data=plot_data,
    x="image_count",
    y="class_name",
    hue="dataset_stage",
    palette="Set2"
)

plt.title(
    "Dataset Distribution Before and After Proposed Cleaning",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Number of Images")
plt.ylabel("Disease Category")

plt.legend(title="Dataset Stage")
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "cleaning_impact.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nReports saved to:", METRICS_DIR)
print("Graph saved to:", PLOTS_DIR)

print("\nDuplicate Analysis Completed Successfully!")
print("No original images were modified or deleted.")
