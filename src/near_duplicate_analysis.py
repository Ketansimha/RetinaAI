
from pathlib import Path
from itertools import combinations

import pandas as pd
import imagehash

from PIL import Image
from tqdm import tqdm


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_dataset.csv"
)

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

# Initial conservative Hamming distance threshold
HASH_THRESHOLD = 4


# --------------------------------------------------
# 2. Calculate perceptual hashes
# --------------------------------------------------

def calculate_perceptual_hashes(df):

    records = []

    print("\nCalculating perceptual hashes...")

    for row in tqdm(
        df.itertuples(index=False),
        total=len(df),
        desc="Image hashing"
    ):

        image_path = (
            PROJECT_ROOT / row.image_path
        )

        with Image.open(image_path) as img:

            perceptual_hash = imagehash.phash(
                img.convert("RGB"),
                hash_size=8
            )

        records.append({
            "image_path": row.image_path,
            "class_name": row.class_name,
            "label": row.label,
            "phash": str(perceptual_hash)
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# 3. Identify near-duplicate candidates
# --------------------------------------------------

def detect_near_duplicates(hash_df):

    records = hash_df.to_dict("records")

    # Convert hashes to integers for fast comparison
    hashes = [
        int(record["phash"], 16)
        for record in records
    ]

    candidates = []

    print("\nComparing image hashes...")

    for i in tqdm(
        range(len(records)),
        desc="Similarity analysis"
    ):

        for j in range(i + 1, len(records)):

            # Hamming distance
            distance = (
                hashes[i] ^ hashes[j]
            ).bit_count()

            if distance <= HASH_THRESHOLD:

                first = records[i]
                second = records[j]

                candidates.append({
                    "image_1": first["image_path"],
                    "image_2": second["image_path"],
                    "class_1": first["class_name"],
                    "class_2": second["class_name"],
                    "hamming_distance": distance,
                    "cross_class": (
                        first["class_name"]
                        != second["class_name"]
                    )
                })

    columns = [
        "image_1",
        "image_2",
        "class_1",
        "class_2",
        "hamming_distance",
        "cross_class"
    ]

    return pd.DataFrame(
        candidates,
        columns=columns
    )


# --------------------------------------------------
# 4. Generate reports
# --------------------------------------------------

def generate_reports(hash_df, candidates):

    hash_df.to_csv(
        METRICS_DIR / "perceptual_hashes.csv",
        index=False
    )

    candidates = candidates.sort_values(
        "hamming_distance"
    )

    candidates.to_csv(
        METRICS_DIR / "near_duplicate_candidates.csv",
        index=False
    )

    cross_class = candidates[
        candidates["cross_class"].eq(True)
    ]

    same_class = candidates[
        candidates["cross_class"].eq(False)
    ]

    cross_class.to_csv(
        METRICS_DIR / "near_duplicate_cross_class.csv",
        index=False
    )

    same_class.to_csv(
        METRICS_DIR / "near_duplicate_same_class.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("NEAR-DUPLICATE ANALYSIS SUMMARY")
    print("=" * 60)

    print("Images analyzed:", len(hash_df))
    print("Hash size: 64 bits")
    print("Hamming threshold:", HASH_THRESHOLD)

    print(
        "Total candidate pairs:",
        len(candidates)
    )

    print(
        "Same-class candidate pairs:",
        len(same_class)
    )

    print(
        "Cross-class candidate pairs:",
        len(cross_class)
    )

    affected_images = set(
        candidates["image_1"]
    ) | set(
        candidates["image_2"]
    )

    print(
        "Unique images involved:",
        len(affected_images)
    )

    print("\nHamming Distance Distribution:")

    if not candidates.empty:

        print(
            candidates["hamming_distance"]
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nFirst 10 Candidate Pairs:")

        print(
            candidates[
                [
                    "class_1",
                    "class_2",
                    "hamming_distance",
                    "cross_class"
                ]
            ]
            .head(10)
            .to_string(index=False)
        )

    else:

        print("No candidate pairs detected.")

    print("\nReports saved to:", METRICS_DIR)

    print(
        "\nNear-Duplicate Analysis "
        "Completed Successfully!"
    )

    print(
        "No original images "
        "were modified or deleted."
    )


# --------------------------------------------------
# 5. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("RETINAL NEAR-DUPLICATE ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(MANIFEST_FILE)

    assert df["sha256"].is_unique, (
        "Exact duplicates remain in the manifest."
    )

    print("Cleaned dataset images:", len(df))

    hash_df = calculate_perceptual_hashes(df)

    candidates = detect_near_duplicates(hash_df)

    generate_reports(
        hash_df,
        candidates
    )
