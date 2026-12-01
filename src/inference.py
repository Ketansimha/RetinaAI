import io
import time
import warnings
import tempfile

from pathlib import Path

import numpy as np
import torch

from PIL import Image, UnidentifiedImageError

from src.preprocessing import preprocess_image
from src.augmentation import get_eval_transforms

from src.model_registry import (
    ModelManager,
    DEFAULT_MODEL
)


# --------------------------------------------------
# 1. Image validation configuration
# --------------------------------------------------

MAX_FILE_SIZE = 20 * 1024 * 1024

MAX_IMAGE_PIXELS = 25_000_000

MIN_IMAGE_SIZE = 224

ALLOWED_FORMATS = {
    "JPEG",
    "PNG"
}


# --------------------------------------------------
# 2. Read image input
# --------------------------------------------------

def read_image_bytes(image_source):

    if isinstance(image_source, (str, Path)):

        path = Path(image_source)

        if not path.is_file():

            raise ValueError("Image file does not exist.")

        if path.stat().st_size > MAX_FILE_SIZE:

            raise ValueError("Image exceeds 20 MiB.")

        data = path.read_bytes()

    elif isinstance(image_source, bytes):

        data = image_source

    elif hasattr(image_source, "getvalue"):

        data = image_source.getvalue()

    else:

        raise TypeError(
            "Unsupported image input type."
        )

    if not data:

        raise ValueError("Image file is empty.")

    if len(data) > MAX_FILE_SIZE:

        raise ValueError("Image exceeds 20 MiB.")

    return data


# --------------------------------------------------
# 3. Validate uploaded image
# --------------------------------------------------

def validate_image(image_source):

    data = read_image_bytes(image_source)

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(
                io.BytesIO(data)
            ) as image:

                image_format = image.format

                width, height = image.size

                if image_format not in ALLOWED_FORMATS:

                    raise ValueError(
                        "Only JPEG and PNG images are supported."
                    )

                if min(width, height) < MIN_IMAGE_SIZE:

                    raise ValueError(
                        "Image must be at least 224 x 224 pixels."
                    )

                if width * height > MAX_IMAGE_PIXELS:

                    raise ValueError(
                        "Image exceeds the pixel limit."
                    )

                image.verify()

            with Image.open(
                io.BytesIO(data)
            ) as image:

                rgb = np.array(
                    image.convert("RGB"),
                    dtype=np.uint8
                )

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ) as error:

        raise ValueError(
            "Invalid or unreadable image."
        ) from error

    if not np.any(
        rgb != rgb[0, 0]
    ):

        raise ValueError(
            "Image contains no meaningful intensity variation."
        )

    return {
        "data": data,
        "format": image_format,
        "width": width,
        "height": height,
        "file_size_bytes": len(data)
    }


# --------------------------------------------------
# 4. Original model-specific preprocessing
# --------------------------------------------------

def prepare_image(image_source, metadata):

    validated = validate_image(image_source)

    suffix = (
        ".jpg"
        if validated["format"] == "JPEG"
        else ".png"
    )

    image_size = int(
        metadata["image_size"]
    )

    # Retain original encoded image bytes.
    # Do not re-encode or compress the input.
    with tempfile.TemporaryDirectory(
        prefix="retinal_inference_"
    ) as temp_dir:

        image_path = (
            Path(temp_dir) / f"input{suffix}"
        )

        image_path.write_bytes(
            validated["data"]
        )

        processed_image = preprocess_image(
            image_path,
            target_size=image_size
        )

    processed_image = np.asarray(
        processed_image
    )

    expected_shape = (
        image_size,
        image_size,
        3
    )

    if processed_image.shape != expected_shape:

        raise RuntimeError(
            "Unexpected preprocessed image dimensions."
        )

    if processed_image.dtype != np.uint8:

        raise RuntimeError(
            "Unexpected preprocessed image datatype."
        )

    transforms = get_eval_transforms(
        mean=tuple(metadata["mean"]),
        std=tuple(metadata["std"])
    )

    tensor = transforms(
        processed_image
    ).unsqueeze(0)

    if tensor.shape != (
        1, 3, image_size, image_size
    ):

        raise RuntimeError(
            "Unexpected model input tensor shape."
        )

    if not torch.isfinite(tensor).all():

        raise RuntimeError(
            "Invalid input tensor values."
        )

    image_info = {
        key: value
        for key, value in validated.items()
        if key != "data"
    }

    return tensor, processed_image, image_info


# --------------------------------------------------
# 5. Inference engine
# --------------------------------------------------

class RetinalInferenceEngine:

    def __init__(self, manager=None):

        self.manager = (
            manager
            if manager is not None
            else ModelManager()
        )

    def predict(
        self,
        image_source,
        experiment=DEFAULT_MODEL
    ):

        total_start = time.perf_counter()

        metadata = self.manager.get_metadata(
            experiment
        )

        # Prepare image
        preprocess_start = time.perf_counter()

        tensor, processed_image, image_info = (
            prepare_image(
                image_source,
                metadata
            )
        )

        preprocessing_ms = (
            time.perf_counter() - preprocess_start
        ) * 1000

        # Protect model selection and inference
        # from simultaneous model switches.
        with self.manager.lock:

            load_start = time.perf_counter()

            model = self.manager.load_model(
                experiment
            )

            model_loading_ms = (
                time.perf_counter() - load_start
            ) * 1000

            inference_start = time.perf_counter()

            with torch.inference_mode():

                logits = model(tensor)

                if logits.shape != (1, 9):

                    raise RuntimeError(
                        "Unexpected model output dimensions."
                    )

                if not torch.isfinite(logits).all():

                    raise RuntimeError(
                        "Non-finite model outputs."
                    )

                probabilities = torch.softmax(
                    logits.float(),
                    dim=1
                )[0].cpu().numpy()

            inference_ms = (
                time.perf_counter()
                - inference_start
            ) * 1000

            del model

        if not np.isfinite(probabilities).all():

            raise RuntimeError(
                "Invalid predicted probabilities."
            )

        if not np.isclose(
            probabilities.sum(),
            1.0,
            atol=1e-6
        ):

            raise RuntimeError(
                "Probability normalization failed."
            )

        class_names = {
            int(label): name
            for name, label
            in metadata["class_mapping"].items()
        }

        predicted_label = int(
            probabilities.argmax()
        )

        probability_records = [
            {
                "label": label,
                "class_name": class_names[label],
                "probability": float(
                    probabilities[label]
                )
            }
            for label in range(9)
        ]

        probability_records.sort(
            key=lambda row: row["probability"],
            reverse=True
        )

        total_ms = (
            time.perf_counter() - total_start
        ) * 1000

        return {
            "experiment": experiment,
            "model": metadata["display_name"],
            "architecture": metadata["architecture"],
            "best_epoch": metadata["best_epoch"],
            "predicted_label": predicted_label,
            "predicted_class": class_names[predicted_label],
            "top_probability": float(
                probabilities[predicted_label]
            ),
            "probabilities": probability_records,
            "preprocessed_image": processed_image,
            "image_info": image_info,
            "model_input_size": metadata["image_size"],
            "preprocessing_ms": preprocessing_ms,
            "model_loading_ms": model_loading_ms,
            "inference_ms": inference_ms,
            "total_ms": total_ms,
            "device": "cpu",
            "research_use_only": True,
            "clinical_validation": False
        }