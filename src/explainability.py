import time
import numbers

import cv2
import numpy as np
import torch

from src.gradcam import (
    SwinGradCAM,
    DEFAULT_TARGET_LAYER,
    create_heatmap_overlay
)

from src.inference import prepare_image

from src.model_registry import (
    ModelManager,
    DEFAULT_MODEL
)


# --------------------------------------------------
# 1. Explainability configuration
# --------------------------------------------------

SUPPORTED_MODELS = (
    "EXP06_swin_tiny_baseline",
    "EXP07_swin_tiny_improved"
)

DEFAULT_ALPHA = 0.40


# --------------------------------------------------
# 2. Explainability engine
# --------------------------------------------------

class RetinalExplainabilityEngine:

    def __init__(self, manager=None):

        self.manager = (
            manager
            if manager is not None
            else ModelManager()
        )

    def available_models(self):

        return {
            experiment: name
            for experiment, name
            in self.manager.available_models().items()
            if experiment in SUPPORTED_MODELS
        }

    def supports_gradcam(self, experiment):

        return (
            experiment in SUPPORTED_MODELS
            and experiment in self.manager.registry
        )

    def explain(
        self,
        image_source,
        experiment=DEFAULT_MODEL,
        target_class=None,
        alpha=DEFAULT_ALPHA
    ):

        total_start = time.perf_counter()

        # --------------------------------------------------
        # Validate model selection
        # --------------------------------------------------

        if not self.supports_gradcam(experiment):

            raise ValueError(
                "Grad-CAM is currently supported only "
                "for Standard and Improved Swin."
            )

        metadata = self.manager.get_metadata(
            experiment
        )

        class_names = {
            int(label): name
            for name, label
            in metadata["class_mapping"].items()
        }

        # --------------------------------------------------
        # Validate target class
        # --------------------------------------------------

        if target_class is not None:

            if isinstance(target_class, str):

                if target_class not in metadata["class_mapping"]:

                    raise ValueError(
                        f"Unknown target class: {target_class}"
                    )

                target_class = metadata[
                    "class_mapping"
                ][target_class]

            elif (
                isinstance(target_class, numbers.Integral)
                and not isinstance(target_class, bool)
            ):

                target_class = int(target_class)

            else:

                raise ValueError(
                    "Target class must be a class name "
                    "or integer label."
                )

            if target_class not in class_names:

                raise ValueError(
                    "Target class must be between 0 and 8."
                )

        # --------------------------------------------------
        # Validate overlay opacity
        # --------------------------------------------------

        alpha = float(alpha)

        if not np.isfinite(alpha) or not 0 <= alpha <= 1:

            raise ValueError(
                "Overlay opacity must be between 0 and 1."
            )

        # --------------------------------------------------
        # Shared inference preprocessing
        # --------------------------------------------------

        preprocessing_start = time.perf_counter()

        tensor, processed_image, image_info = (
            prepare_image(
                image_source,
                metadata
            )
        )

        preprocessing_ms = (
            time.perf_counter() - preprocessing_start
        ) * 1000

        # --------------------------------------------------
        # Load model and generate Grad-CAM
        # --------------------------------------------------

        with self.manager.lock:

            loading_start = time.perf_counter()

            model = self.manager.load_model(
                experiment
            )

            model_loading_ms = (
                time.perf_counter() - loading_start
            ) * 1000

            model.eval()

            gradcam_start = time.perf_counter()

            # Grad-CAM requires autograd.
            # Do not use torch.inference_mode() here.

            with torch.inference_mode(False):

                with torch.enable_grad():

                    with SwinGradCAM(
                        model=model,
                        target_layer=DEFAULT_TARGET_LAYER
                    ) as gradcam:

                        cam_result = gradcam.generate(
                            image_tensor=tensor,
                            target_class=target_class
                        )

            gradcam_ms = (
                time.perf_counter() - gradcam_start
            ) * 1000

            del model

        # --------------------------------------------------
        # Verify heatmap integrity
        # --------------------------------------------------

        heatmap = np.asarray(
            cam_result["heatmap"],
            dtype=np.float32
        )

        native_cam = np.asarray(
            cam_result["native_cam"],
            dtype=np.float32
        )

        image_size = metadata["image_size"]

        if heatmap.shape != (image_size, image_size):

            raise RuntimeError(
                "Unexpected Grad-CAM heatmap dimensions."
            )

        if native_cam.shape != (7, 7):

            raise RuntimeError(
                "Unexpected native Swin activation dimensions."
            )

        if not np.isfinite(heatmap).all():

            raise RuntimeError(
                "Non-finite heatmap values."
            )

        if not np.isfinite(native_cam).all():

            raise RuntimeError(
                "Non-finite native activation values."
            )

        if heatmap.min() < 0 or heatmap.max() > 1:

            raise RuntimeError(
                "Heatmap normalization failed."
            )

        # --------------------------------------------------
        # Generate visualizations
        # --------------------------------------------------

        colored_heatmap = cv2.applyColorMap(
            (heatmap * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )

        colored_heatmap = cv2.cvtColor(
            colored_heatmap,
            cv2.COLOR_BGR2RGB
        )

        overlay = create_heatmap_overlay(
            rgb_image=processed_image,
            heatmap=heatmap,
            alpha=alpha
        )

        predicted_label = int(
            cam_result["predicted_class"]
        )

        target_label = int(
            cam_result["target_class"]
        )

        probabilities = np.asarray(
            cam_result["probabilities"]
        )

        if (
            probabilities.shape != (9,)
            or not np.isfinite(probabilities).all()
            or not np.isclose(
                probabilities.sum(), 1.0, atol=1e-6
            )
        ):

            raise RuntimeError(
                "Invalid Grad-CAM prediction probabilities."
            )

        if predicted_label != int(probabilities.argmax()):

            raise RuntimeError(
                "Grad-CAM predicted label mismatch."
            )

        total_ms = (
            time.perf_counter() - total_start
        ) * 1000

        # --------------------------------------------------
        # Return application-ready results
        # --------------------------------------------------

        return {
            "experiment": experiment,
            "model": metadata["display_name"],
            "architecture": metadata["architecture"],
            "target_layer": DEFAULT_TARGET_LAYER,

            "predicted_label": predicted_label,
            "predicted_class": class_names[predicted_label],

            "target_label": target_label,
            "target_class": class_names[target_label],

            "predicted_probability": float(
                cam_result["predicted_probability"]
            ),

            "target_probability": float(
                cam_result["target_probability"]
            ),

            "probabilities": probabilities,

            "processed_image": processed_image,
            "heatmap": heatmap,
            "native_cam": native_cam,
            "colored_heatmap": colored_heatmap,
            "overlay": overlay,

            "alpha": alpha,

            "native_shape": native_cam.shape,
            "heatmap_shape": heatmap.shape,

            "activation_shape": (
                cam_result["activation_shape"]
            ),

            "gradient_shape": (
                cam_result["gradient_shape"]
            ),

            "degenerate_heatmap": bool(
                cam_result["degenerate_heatmap"]
            ),

            "image_info": image_info,

            "preprocessing_ms": preprocessing_ms,
            "model_loading_ms": model_loading_ms,
            "gradcam_ms": gradcam_ms,
            "total_ms": total_ms,

            "device": "cpu",
            "research_use_only": True,
            "clinical_localization_validated": False
        }