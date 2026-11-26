
from pathlib import Path

import cv2
import numpy as np

from PIL import Image


# --------------------------------------------------
# 1. Preprocessing configuration
# --------------------------------------------------

IMAGE_SIZE = 224

CROP_THRESHOLD = 10

IMAGENET_MEAN = (
    0.485,
    0.456,
    0.406
)

IMAGENET_STD = (
    0.229,
    0.224,
    0.225
)


# --------------------------------------------------
# 2. Load RGB image
# --------------------------------------------------

def load_rgb_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as img:

        image = np.array(
            img.convert("RGB")
        )

    return image


# --------------------------------------------------
# 3. Crop black borders
# --------------------------------------------------

def crop_black_borders(
    image,
    threshold=CROP_THRESHOLD
):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Identify non-black pixels
    mask = gray > threshold

    coordinates = cv2.findNonZero(
        mask.astype(np.uint8)
    )

    # Return original image if no region is found
    if coordinates is None:
        return image

    x, y, width, height = (
        cv2.boundingRect(coordinates)
    )

    original_height, original_width = (
        image.shape[:2]
    )

    # Safety check against excessive cropping
    if (
        width < original_width * 0.5
        or height < original_height * 0.5
    ):
        return image

    cropped_image = image[
        y:y + height,
        x:x + width
    ]

    return cropped_image


# --------------------------------------------------
# 4. Resize while preserving aspect ratio
# --------------------------------------------------

def resize_with_padding(
    image,
    target_size=IMAGE_SIZE
):

    height, width = image.shape[:2]

    scale = target_size / max(
        height,
        width
    )

    new_width = max(
        1,
        round(width * scale)
    )

    new_height = max(
        1,
        round(height * scale)
    )

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation
    )

    top = (
        target_size - new_height
    ) // 2

    bottom = (
        target_size - new_height - top
    )

    left = (
        target_size - new_width
    ) // 2

    right = (
        target_size - new_width - left
    )

    padded_image = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    return padded_image


# --------------------------------------------------
# 5. Complete preprocessing pipeline
# --------------------------------------------------

def preprocess_image(
    image_path,
    target_size=IMAGE_SIZE
):

    image = load_rgb_image(image_path)

    image = crop_black_borders(image)

    image = resize_with_padding(
        image,
        target_size
    )

    assert image.shape == (
        target_size,
        target_size,
        3
    ), "Unexpected image shape."

    return image
