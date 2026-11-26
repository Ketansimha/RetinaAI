
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import (
    load_rgb_image,
    crop_black_borders,
    preprocess_image
)


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "train.csv"
)

PLOTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "plots"
)

PLOTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. Select one training image per class
# --------------------------------------------------

df = pd.read_csv(TRAIN_FILE)

samples = (
    df.groupby("class_name")
    .sample(
        n=1,
        random_state=42
    )
    .sort_values("label")
)

print("=" * 60)
print("RETINAL IMAGE PREPROCESSING TEST")
print("=" * 60)

print("Classes selected:", len(samples))


# --------------------------------------------------
# 3. Create visual comparison
# --------------------------------------------------

fig, axes = plt.subplots(
    len(samples),
    3,
    figsize=(10, 3 * len(samples))
)

for index, row in enumerate(
    samples.itertuples(index=False)
):

    image_path = (
        PROJECT_ROOT / row.image_path
    )

    original = load_rgb_image(
        image_path
    )

    cropped = crop_black_borders(
        original
    )

    processed = preprocess_image(
        image_path
    )

    # Verify final shape and data type
    assert processed.shape == (
        224, 224, 3
    )

    assert str(processed.dtype) == "uint8"

    print(
        f"\nClass: {row.class_name}"
    )

    print(
        "Original Shape:",
        original.shape
    )

    print(
        "Cropped Shape:",
        cropped.shape
    )

    print(
        "Processed Shape:",
        processed.shape
    )

    axes[index, 0].imshow(original)

    axes[index, 0].set_title(
        f"{row.class_name}\nOriginal",
        fontsize=10
    )

    axes[index, 1].imshow(cropped)

    axes[index, 1].set_title(
        "Border Cropped",
        fontsize=10
    )

    axes[index, 2].imshow(processed)

    axes[index, 2].set_title(
        "Resized (224 x 224)",
        fontsize=10
    )

    for column in range(3):

        axes[index, column].axis("off")


# --------------------------------------------------
# 4. Save output
# --------------------------------------------------

fig.suptitle(
    "Retinal Image Preprocessing Comparison",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0, 0, 1, 0.98]
)

output_path = (
    PLOTS_DIR / "preprocessing_comparison.png"
)

fig.savefig(
    output_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

print("\n" + "=" * 60)

print("All preprocessing shape checks passed!")

print("Classes tested:", len(samples))

print("Output image size: 224 x 224 x 3")

print("Comparison saved to:", output_path)

print("Preprocessing Test Successful!")

print("=" * 60)
