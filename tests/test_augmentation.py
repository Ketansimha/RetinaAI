
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.preprocessing import (
    preprocess_image,
    IMAGENET_MEAN,
    IMAGENET_STD
)

from src.augmentation import (
    get_train_transforms,
    get_eval_transforms
)


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT / "data" / "splits" / "train.csv"
)

PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)

NUM_AUGMENTATIONS = 4


# --------------------------------------------------
# 2. Reverse normalization for visualization
# --------------------------------------------------

def denormalize(image):

    mean = torch.tensor(
        IMAGENET_MEAN
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD
    ).view(3, 1, 1)

    image = image * std + mean

    image = image.clamp(0, 1)

    return image.permute(1, 2, 0).numpy()


# --------------------------------------------------
# 3. Select training samples
# --------------------------------------------------

df = pd.read_csv(TRAIN_FILE)

samples = (
    df.groupby("class_name")
    .sample(n=1, random_state=42)
    .sort_values("label")
)

train_transform = get_train_transforms()
eval_transform = get_eval_transforms()


# --------------------------------------------------
# 4. Generate augmentation comparison
# --------------------------------------------------

print("=" * 60)
print("RETINAL DATA AUGMENTATION TEST")
print("=" * 60)

fig, axes = plt.subplots(
    len(samples),
    NUM_AUGMENTATIONS + 1,
    figsize=(15, len(samples) * 3)
)

for index, row in enumerate(
    samples.itertuples(index=False)
):

    image_path = PROJECT_ROOT / row.image_path

    image = preprocess_image(image_path)

    original = eval_transform(image)

    axes[index, 0].imshow(
        denormalize(original)
    )

    axes[index, 0].set_title(
        f"{row.class_name}\nOriginal",
        fontsize=10
    )

    axes[index, 0].axis("off")

    for aug_index in range(NUM_AUGMENTATIONS):

        augmented = train_transform(image)

        assert augmented.shape == (3, 224, 224)

        assert torch.isfinite(augmented).all()

        axes[index, aug_index + 1].imshow(
            denormalize(augmented)
        )

        axes[index, aug_index + 1].set_title(
            f"Augmentation {aug_index + 1}",
            fontsize=10
        )

        axes[index, aug_index + 1].axis("off")

    print(f"{row.class_name}: PASSED")


# --------------------------------------------------
# 5. Save visualization
# --------------------------------------------------

fig.suptitle(
    "Retinal Training Data Augmentation",
    fontsize=18,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0, 0, 1, 0.98]
)

output_path = (
    PLOTS_DIR / "augmentation_comparison.png"
)

fig.savefig(
    output_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

print("\n" + "=" * 60)

print("Classes tested:", len(samples))

print(
    "Augmented samples generated:",
    len(samples) * NUM_AUGMENTATIONS
)

print("All tensor checks passed!")

print("Visualization saved to:", output_path)

print("Augmentation Test Successful!")

print("=" * 60)
