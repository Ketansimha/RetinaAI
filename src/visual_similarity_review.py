
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

REVIEW_DIR = (
    PROJECT_ROOT
    / "results"
    / "plots"
    / "similarity_review"
)

INPUT_FILE = (
    METRICS_DIR / "similarity_verification.csv"
)

REVIEW_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. Load candidate pairs
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

candidates = df[
    df["ssim_score"] >= 0.95
].copy()

candidates = candidates.sort_values(
    "ssim_score",
    ascending=False
).reset_index(drop=True)

candidates.insert(
    0,
    "pair_id",
    [
        f"pair_{i:03d}"
        for i in range(1, len(candidates) + 1)
    ]
)


# --------------------------------------------------
# 3. Create review directories
# --------------------------------------------------

FOLDERS = {
    "high_cross_class":
        REVIEW_DIR / "high_cross_class",

    "high_same_class":
        REVIEW_DIR / "high_same_class",

    "additional_review":
        REVIEW_DIR / "additional_review"
}

for folder in FOLDERS.values():

    folder.mkdir(
        parents=True,
        exist_ok=True
    )


# --------------------------------------------------
# 4. Load images for display
# --------------------------------------------------

def load_display_image(relative_path):

    image_path = PROJECT_ROOT / relative_path

    with Image.open(image_path) as img:

        image = img.convert("RGB")

        image.thumbnail((900, 900))

    return image


# --------------------------------------------------
# 5. Generate comparison images
# --------------------------------------------------

def generate_comparison(row):

    image_1 = load_display_image(row.image_1)
    image_2 = load_display_image(row.image_2)

    if row.ssim_score >= 0.98:

        if row.cross_class:
            category = "high_cross_class"

        else:
            category = "high_same_class"

    else:
        category = "additional_review"

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 6)
    )

    axes[0].imshow(image_1)

    axes[0].set_title(
        f"Image A: {row.class_1}",
        fontsize=11
    )

    axes[0].axis("off")

    axes[1].imshow(image_2)

    axes[1].set_title(
        f"Image B: {row.class_2}",
        fontsize=11
    )

    axes[1].axis("off")

    fig.suptitle(
        f"{row.pair_id} | "
        f"SSIM: {row.ssim_score:.5f} | "
        f"Hamming: {row.hamming_distance}",
        fontsize=14,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    filename = (
        f"{row.pair_id}_"
        f"ssim_{row.ssim_score:.4f}.jpg"
    )

    output_path = (
        FOLDERS[category] / filename
    )

    fig.savefig(
        output_path,
        dpi=130,
        bbox_inches="tight"
    )

    plt.close(fig)

    return (
        category,
        str(
            output_path.relative_to(
                PROJECT_ROOT
            )
        ).replace("\\", "/")
    )


# --------------------------------------------------
# 6. Generate visual review report
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("VISUAL SIMILARITY REVIEW")
    print("=" * 60)

    print(
        "Pairs selected for review:",
        len(candidates)
    )

    review_records = []

    for row in tqdm(
        candidates.itertuples(index=False),
        total=len(candidates),
        desc="Generating comparisons"
    ):

        category, output_path = (
            generate_comparison(row)
        )

        review_records.append({
            "pair_id": row.pair_id,
            "image_1": row.image_1,
            "image_2": row.image_2,
            "class_1": row.class_1,
            "class_2": row.class_2,
            "hamming_distance":
                row.hamming_distance,
            "ssim_score": row.ssim_score,
            "cross_class": row.cross_class,
            "review_category": category,
            "comparison_path": output_path,
            "review_decision": "pending"
        })

    review_df = pd.DataFrame(
        review_records
    )

    review_df.to_csv(
        METRICS_DIR / "visual_review_manifest.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("VISUAL REVIEW SUMMARY")
    print("=" * 60)

    print(
        "Total comparison images:",
        len(review_df)
    )

    print("\nReview categories:")

    print(
        review_df["review_category"]
        .value_counts()
        .to_string()
    )

    print("\nHigh-similarity cross-class pairs:")

    cross_class = review_df[
        review_df["review_category"]
        == "high_cross_class"
    ]

    print(
        cross_class[
            [
                "pair_id",
                "class_1",
                "class_2",
                "ssim_score"
            ]
        ].to_string(index=False)
    )

    print(
        "\nComparison images saved to:",
        REVIEW_DIR
    )

    print(
        "\nReview manifest saved to:",
        METRICS_DIR / "visual_review_manifest.csv"
    )

    print(
        "\nVisual Review Generation Successful!"
    )

    print(
        "No original images were modified or deleted."
    )
