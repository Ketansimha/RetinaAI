
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit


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
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
CONFIG_DIR = PROJECT_ROOT / "configs"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Splitting configuration
# --------------------------------------------------

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

N_CANDIDATES = 300


# --------------------------------------------------
# 3. Load final dataset
# --------------------------------------------------

df = pd.read_csv(DATASET_FILE)

assert df["image_path"].is_unique
assert df["sha256"].is_unique
assert df["group_id"].notna().all()

labels = sorted(df["label"].unique())

class_totals = (
    df["label"]
    .value_counts()
    .reindex(labels, fill_value=0)
    .to_numpy()
)

print("=" * 60)
print("GROUP-AWARE DATASET SPLITTING")
print("=" * 60)

print("Total images:", len(df))
print("Total classes:", len(labels))
print("Similarity groups:", df["group_id"].nunique())


# --------------------------------------------------
# 4. Evaluate split quality
# --------------------------------------------------

def split_score(train, val, test):

    score = 0.0

    for subset, ratio in [
        (train, TRAIN_RATIO),
        (val, VAL_RATIO),
        (test, TEST_RATIO)
    ]:

        counts = (
            subset["label"]
            .value_counts()
            .reindex(labels, fill_value=0)
            .to_numpy()
        )

        # Reject subsets missing any category
        if np.any(counts == 0):
            return float("inf")

        target = class_totals * ratio

        # Class distribution deviation
        class_error = np.mean(
            ((counts - target) / target) ** 2
        )

        # Total split size deviation
        size_error = (
            (len(subset) / len(df) - ratio)
            / ratio
        ) ** 2

        score += class_error + size_error

    return score


# --------------------------------------------------
# 5. Find a balanced group-aware split
# --------------------------------------------------

def create_splits():

    best_score = float("inf")
    best_splits = None
    best_seed = None

    print("\nSearching for balanced dataset splits...")

    for offset in range(N_CANDIDATES):

        seed = RANDOM_SEED + offset

        # First split: training and remaining data
        first_splitter = GroupShuffleSplit(
            n_splits=1,
            train_size=TRAIN_RATIO,
            random_state=seed
        )

        train_idx, temp_idx = next(
            first_splitter.split(
                df,
                groups=df["group_id"]
            )
        )

        train = df.iloc[train_idx].copy()
        temp = df.iloc[temp_idx].copy()

        # Second split: validation and testing
        second_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.50,
            random_state=seed
        )

        val_idx, test_idx = next(
            second_splitter.split(
                temp,
                groups=temp["group_id"]
            )
        )

        val = temp.iloc[val_idx].copy()
        test = temp.iloc[test_idx].copy()

        score = split_score(train, val, test)

        if score < best_score:

            best_score = score

            best_splits = (
                train.copy(),
                val.copy(),
                test.copy()
            )

            best_seed = seed

    if best_splits is None:
        raise RuntimeError(
            "Could not create a valid dataset split."
        )

    print("Selected random seed:", best_seed)
    print("Split balance score:", round(best_score, 6))

    return (*best_splits, best_seed, best_score)


# --------------------------------------------------
# 6. Check for overlap
# --------------------------------------------------

def verify_splits(train, val, test):

    for column in [
        "image_path",
        "sha256",
        "group_id"
    ]:

        train_values = set(train[column])
        val_values = set(val[column])
        test_values = set(test[column])

        assert not train_values.intersection(
            val_values
        ), f"Train-validation overlap: {column}"

        assert not train_values.intersection(
            test_values
        ), f"Train-test overlap: {column}"

        assert not val_values.intersection(
            test_values
        ), f"Validation-test overlap: {column}"

        print(f"No overlap in {column}: PASSED")

    assert (
        len(train) + len(val) + len(test) == len(df)
    ), "Dataset accounting mismatch."

    for subset in [train, val, test]:

        assert set(subset["label"]) == set(labels)

    print("All images accounted for: PASSED")
    print("All categories present in each split: PASSED")


# --------------------------------------------------
# 7. Save splits and reports
# --------------------------------------------------

def save_splits(
    train,
    val,
    test,
    best_seed,
    best_score
):

    train["split"] = "train"
    val["split"] = "validation"
    test["split"] = "test"

    train.to_csv(
        SPLIT_DIR / "train.csv",
        index=False
    )

    val.to_csv(
        SPLIT_DIR / "validation.csv",
        index=False
    )

    test.to_csv(
        SPLIT_DIR / "test.csv",
        index=False
    )

    combined = pd.concat(
        [train, val, test],
        ignore_index=True
    )

    combined.to_csv(
        SPLIT_DIR / "all_splits.csv",
        index=False
    )

    distribution = pd.crosstab(
        combined["class_name"],
        combined["split"]
    )

    distribution = distribution.reindex(
        columns=["train", "validation", "test"],
        fill_value=0
    )

    distribution["total"] = distribution.sum(axis=1)

    distribution.to_csv(
        METRICS_DIR / "split_distribution.csv"
    )

    # Save configuration for reproducibility
    config = {
        "random_seed": int(best_seed),
        "candidate_count": N_CANDIDATES,
        "balance_score": float(best_score),
        "target_ratios": {
            "train": TRAIN_RATIO,
            "validation": VAL_RATIO,
            "test": TEST_RATIO
        },
        "actual_counts": {
            "train": len(train),
            "validation": len(val),
            "test": len(test)
        },
        "group_column": "group_id",
        "total_images": len(combined),
        "num_classes": len(labels)
    }

    with open(
        CONFIG_DIR / "split_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(config, file, indent=4)

    # Generate split distribution graph
    plot_data = (
        distribution
        .drop(columns="total")
        .reset_index()
        .melt(
            id_vars="class_name",
            var_name="dataset_split",
            value_name="image_count"
        )
    )

    plt.figure(figsize=(13, 8))

    sns.barplot(
        data=plot_data,
        x="image_count",
        y="class_name",
        hue="dataset_split",
        palette="Set2",
        hue_order=[
            "train",
            "validation",
            "test"
        ]
    )

    plt.title(
        "Group-Aware Dataset Split Distribution",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Number of Images")
    plt.ylabel("Disease Category")
    plt.legend(title="Dataset Split")
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "split_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return distribution


# --------------------------------------------------
# 8. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    train, val, test, seed, score = create_splits()

    print("\nDATA LEAKAGE CHECKS")
    print("-" * 60)

    verify_splits(train, val, test)

    distribution = save_splits(
        train,
        val,
        test,
        seed,
        score
    )

    print("\n" + "=" * 60)
    print("DATASET SPLIT SUMMARY")
    print("=" * 60)

    for name, subset in [
        ("Training", train),
        ("Validation", val),
        ("Testing", test)
    ]:

        percentage = len(subset) / len(df) * 100

        print(
            f"{name}: {len(subset)} images "
            f"({percentage:.2f}%)"
        )

        print(
            f"{name} groups:",
            subset["group_id"].nunique()
        )

    print("\nTotal images:", len(df))

    print("\nClass Distribution by Split:")

    print(distribution.to_string())

    print("\nDataset splits saved to:", SPLIT_DIR)

    print("\nDataset Splitting Successful!")
    print("All overlap checks passed!")
    print("No original images were modified.")
