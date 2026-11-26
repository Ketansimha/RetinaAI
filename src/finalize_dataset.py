
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

CLEANED_FILE = PROCESSED_DIR / "cleaned_dataset.csv"

REVIEW_FILE = (
    METRICS_DIR / "visual_review_manifest.csv"
)

REVIEW_THRESHOLD = 0.95

# Four visually inspected conflicting pairs
EXCLUDE_PAIR_IDS = {
    "pair_015",
    "pair_021",
    "pair_023",
    "pair_032"
}


# --------------------------------------------------
# 2. Load dataset and review records
# --------------------------------------------------

df = pd.read_csv(CLEANED_FILE)

review = pd.read_csv(REVIEW_FILE)

assert df["sha256"].is_unique
assert df["image_path"].is_unique

assert EXCLUDE_PAIR_IDS.issubset(
    set(review["pair_id"])
), "Reviewed pair IDs are missing."

print("=" * 60)
print("FINAL DATASET PREPARATION")
print("=" * 60)

print("Initial cleaned images:", len(df))


# --------------------------------------------------
# 3. Create similarity groups
# --------------------------------------------------

# Union-Find groups connected images together
parent = {
    path: path
    for path in df["image_path"]
}


def find(path):

    while parent[path] != path:

        parent[path] = parent[parent[path]]
        path = parent[path]

    return path


def union(path_a, path_b):

    root_a = find(path_a)
    root_b = find(path_b)

    if root_a != root_b:

        # Deterministic representative
        first, second = sorted(
            [root_a, root_b]
        )

        parent[second] = first


# Group high-similarity and review candidates
similar_pairs = review[
    review["ssim_score"] >= REVIEW_THRESHOLD
].copy()

for row in similar_pairs.itertuples(index=False):

    union(row.image_1, row.image_2)

df["group_root"] = df["image_path"].map(find)


# --------------------------------------------------
# 4. Exclude reviewed conflicting groups
# --------------------------------------------------

confirmed_review = review[
    review["pair_id"].isin(EXCLUDE_PAIR_IDS)
].copy()

conflicting_paths = (
    set(confirmed_review["image_1"])
    | set(confirmed_review["image_2"])
)

conflicting_roots = {
    find(path)
    for path in conflicting_paths
}

exclusion_mask = df["group_root"].isin(
    conflicting_roots
)

excluded = df[exclusion_mask].copy()

excluded["exclusion_reason"] = (
    "linked_to_reviewed_cross_class_pair"
)

final_df = df[~exclusion_mask].copy()

confirmed_review["review_decision"] = (
    "likely_duplicate_conflicting_labels"
)


# --------------------------------------------------
# 5. Assign group identifiers
# --------------------------------------------------

unique_roots = sorted(
    final_df["group_root"].unique()
)

group_mapping = {
    root: f"group_{index:05d}"
    for index, root in enumerate(unique_roots)
}

final_df["group_id"] = (
    final_df["group_root"]
    .map(group_mapping)
)

final_df = final_df.drop(
    columns=["group_root"]
)

final_df = final_df.sort_values(
    ["label", "image_path"]
).reset_index(drop=True)


# --------------------------------------------------
# 6. Safety verification
# --------------------------------------------------

assert final_df["sha256"].is_unique
assert final_df["image_path"].is_unique

assert final_df["group_id"].notna().all()

assert (
    len(final_df) + len(excluded) == len(df)
), "Dataset accounting mismatch."

assert set(final_df["label"]) == set(df["label"]), (
    "A classification category was completely removed."
)

retained_paths = set(final_df["image_path"])

path_to_group = final_df.set_index(
    "image_path"
)["group_id"].to_dict()

# Verify that retained similarity pairs
# belong to the same group
for row in similar_pairs.itertuples(index=False):

    if (
        row.image_1 in retained_paths
        and row.image_2 in retained_paths
    ):

        assert (
            path_to_group[row.image_1]
            == path_to_group[row.image_2]
        ), "Similarity group mismatch."


# --------------------------------------------------
# 7. Analyze similarity groups
# --------------------------------------------------

group_sizes = (
    final_df.groupby("group_id")
    .size()
)

multi_image_groups = group_sizes[
    group_sizes > 1
]

mixed_label_groups = (
    final_df.groupby("group_id")["label"]
    .nunique()
)

mixed_label_groups = mixed_label_groups[
    mixed_label_groups > 1
]


# --------------------------------------------------
# 8. Save final dataset
# --------------------------------------------------

final_df.to_csv(
    PROCESSED_DIR / "final_dataset.csv",
    index=False
)

excluded.to_csv(
    METRICS_DIR / "near_duplicate_exclusions.csv",
    index=False
)

confirmed_review.to_csv(
    METRICS_DIR / "reviewed_conflicting_pairs.csv",
    index=False
)

group_sizes.rename("image_count").to_csv(
    METRICS_DIR / "similarity_group_sizes.csv"
)


# --------------------------------------------------
# 9. Class distribution
# --------------------------------------------------

distribution = (
    final_df.groupby(["label", "class_name"])
    .size()
    .reset_index(name="image_count")
    .sort_values("label")
)

distribution["percentage"] = (
    distribution["image_count"]
    / len(final_df) * 100
).round(2)

distribution.to_csv(
    METRICS_DIR / "final_class_distribution.csv",
    index=False
)


# --------------------------------------------------
# 10. Generate class distribution graph
# --------------------------------------------------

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
    "Final Retinal Dataset Class Distribution",
    fontsize=15,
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
    PLOTS_DIR / "final_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 11. Final summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL DATASET SUMMARY")
print("=" * 60)

print("Initial cleaned images:", len(df))

print(
    "Reviewed conflicting pairs:",
    len(confirmed_review)
)

print(
    "Additional excluded images:",
    len(excluded)
)

print("Final dataset images:", len(final_df))

print(
    "Total excluded from original dataset:",
    5335 - len(final_df)
)

print(
    "Final categories:",
    final_df["label"].nunique()
)

print(
    "Independent similarity groups:",
    len(group_sizes)
)

print(
    "Multi-image groups:",
    len(multi_image_groups)
)

print(
    "Images in multi-image groups:",
    multi_image_groups.sum()
)

print(
    "Mixed-label similarity groups:",
    len(mixed_label_groups)
)

print(
    "Largest similarity group:",
    group_sizes.max()
)

print("\nFinal Class Distribution:")

print(
    distribution.to_string(index=False)
)

print(
    "\nClass Imbalance Ratio:",
    f"{distribution['image_count'].max() / distribution['image_count'].min():.2f}:1"
)

print(
    "\nFinal dataset manifest:",
    PROCESSED_DIR / "final_dataset.csv"
)

print("\nAll dataset consistency checks passed!")

print("No original images were modified or deleted.")

print("\nFinal Dataset Preparation Successful!")
