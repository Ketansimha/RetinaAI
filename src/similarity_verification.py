
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from skimage.metrics import structural_similarity
from tqdm import tqdm


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

CANDIDATE_FILE = (
    METRICS_DIR / "near_duplicate_candidates.csv"
)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256

HIGH_THRESHOLD = 0.98
REVIEW_THRESHOLD = 0.95


# --------------------------------------------------
# 2. Load and resize images
# --------------------------------------------------

@lru_cache(maxsize=256)
def load_image(relative_path):

    image_path = PROJECT_ROOT / relative_path

    with Image.open(image_path) as img:

        img = img.convert("RGB")

        image = np.array(img)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    resized = cv2.resize(
        gray,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return resized


# --------------------------------------------------
# 3. Verify candidate pairs
# --------------------------------------------------

def verify_candidates(candidates):

    records = []

    for row in tqdm(
        candidates.itertuples(index=False),
        total=len(candidates),
        desc="SSIM verification"
    ):

        image_1 = load_image(row.image_1)
        image_2 = load_image(row.image_2)

        score = structural_similarity(
            image_1,
            image_2,
            data_range=255
        )

        if score >= HIGH_THRESHOLD:
            category = "high_similarity"

        elif score >= REVIEW_THRESHOLD:
            category = "review_required"

        else:
            category = "lower_similarity"

        records.append({
            "image_1": row.image_1,
            "image_2": row.image_2,
            "class_1": row.class_1,
            "class_2": row.class_2,
            "hamming_distance": row.hamming_distance,
            "cross_class": row.cross_class,
            "ssim_score": float(score),
            "similarity_category": category
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# 4. Save verification reports
# --------------------------------------------------

def generate_reports(df):

    df = df.sort_values(
        "ssim_score",
        ascending=False
    )

    high = df[
        df["similarity_category"]
        == "high_similarity"
    ].copy()

    review = df[
        df["similarity_category"]
        == "review_required"
    ].copy()

    lower = df[
        df["similarity_category"]
        == "lower_similarity"
    ].copy()

    high_cross_class = high[
        high["cross_class"].eq(True)
    ].copy()

    high_same_class = high[
        high["cross_class"].eq(False)
    ].copy()

    df.to_csv(
        METRICS_DIR / "similarity_verification.csv",
        index=False
    )

    high.to_csv(
        METRICS_DIR / "high_similarity_pairs.csv",
        index=False
    )

    review.to_csv(
        METRICS_DIR / "similarity_review_pairs.csv",
        index=False
    )

    high_cross_class.to_csv(
        METRICS_DIR / "high_similarity_cross_class.csv",
        index=False
    )

    high_same_class.to_csv(
        METRICS_DIR / "high_similarity_same_class.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("SSIM VERIFICATION SUMMARY")
    print("=" * 60)

    print("Candidate pairs analyzed:", len(df))

    print(
        "High-similarity pairs (SSIM >= 0.98):",
        len(high)
    )

    print(
        "Review pairs (0.95 <= SSIM < 0.98):",
        len(review)
    )

    print(
        "Lower-similarity pairs (SSIM < 0.95):",
        len(lower)
    )

    print(
        "High-similarity same-class pairs:",
        len(high_same_class)
    )

    print(
        "High-similarity cross-class pairs:",
        len(high_cross_class)
    )

    affected = (
        set(high["image_1"])
        | set(high["image_2"])
    )

    print(
        "Unique images in high-similarity pairs:",
        len(affected)
    )

    print("\nSSIM Statistics:")

    print(
        df["ssim_score"]
        .describe()
        .round(4)
        .to_string()
    )

    print("\nSimilarity by Hamming Distance:")

    print(
        df.groupby("hamming_distance")["ssim_score"]
        .agg(["count", "mean", "min", "max"])
        .round(4)
        .to_string()
    )

    print("\nTop 10 Similarity Candidates:")

    print(
        df[
            [
                "class_1",
                "class_2",
                "hamming_distance",
                "ssim_score",
                "cross_class"
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    # Plot SSIM distribution
    plt.figure(figsize=(10, 6))

    plt.hist(
        df["ssim_score"],
        bins=50,
        color="steelblue",
        edgecolor="white"
    )

    plt.axvline(
        REVIEW_THRESHOLD,
        color="orange",
        linestyle="--",
        label="Review threshold: 0.95"
    )

    plt.axvline(
        HIGH_THRESHOLD,
        color="red",
        linestyle="--",
        label="High similarity: 0.98"
    )

    plt.title(
        "Structural Similarity Distribution"
    )

    plt.xlabel("SSIM Score")
    plt.ylabel("Number of Candidate Pairs")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "ssim_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nReports saved to:", METRICS_DIR)

    print(
        "\nSimilarity Verification Completed!"
    )

    print(
        "No original images were modified or deleted."
    )


# --------------------------------------------------
# 5. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("RETINAL IMAGE SIMILARITY VERIFICATION")
    print("=" * 60)

    candidates = pd.read_csv(CANDIDATE_FILE)

    print("Candidate pairs:", len(candidates))
    print("Comparison resolution:", IMAGE_SIZE)

    results = verify_candidates(candidates)

    generate_reports(results)

    load_image.cache_clear()
