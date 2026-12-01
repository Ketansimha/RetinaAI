
import numpy as np
import torch
import torch.nn.functional as F
import cv2

from src.preprocessing import preprocess_image
from src.augmentation import get_eval_transforms


DEFAULT_TARGET_LAYER = "layers.3.blocks.1.norm1"


class SwinGradCAM:

    def __init__(
        self,
        model,
        target_layer=DEFAULT_TARGET_LAYER
    ):

        self.model = model
        self.model.eval()

        modules = dict(model.named_modules())

        if target_layer not in modules:

            raise ValueError(
                f"Target layer not found: {target_layer}"
            )

        self.target_layer_name = target_layer
        self.target_layer = modules[target_layer]

        self.activation = None

        self.handle = (
            self.target_layer.register_forward_hook(
                self._capture_activation
            )
        )

    def _capture_activation(
        self,
        module,
        inputs,
        output
    ):

        self.activation = output

    def generate(
        self,
        image_tensor,
        target_class=None
    ):

        if image_tensor.ndim == 3:

            image_tensor = image_tensor.unsqueeze(0)

        assert image_tensor.ndim == 4
        assert image_tensor.shape[0] == 1

        device = next(
            self.model.parameters()
        ).device

        image_tensor = (
            image_tensor.detach()
            .clone()
            .to(device)
            .float()
            .requires_grad_(True)
        )

        self.activation = None

        try:

            with torch.enable_grad():

                logits = self.model(image_tensor)

                probabilities = torch.softmax(
                    logits.detach().float(),
                    dim=1
                )

                predicted_class = int(
                    probabilities.argmax(dim=1).item()
                )

                if target_class is None:

                    target_class = predicted_class

                target_class = int(target_class)

                assert 0 <= target_class < logits.shape[1]

                activation = self.activation

                assert activation is not None

                gradients = torch.autograd.grad(
                    outputs=logits[0, target_class],
                    inputs=activation
                )[0]

            assert activation.ndim == 4
            assert gradients.shape == activation.shape

            assert torch.isfinite(activation).all()
            assert torch.isfinite(gradients).all()

            assert gradients.abs().sum().item() > 0

            # Swin uses NHWC feature representations.

            activation = (
                activation.detach()
                .float()
                .permute(0, 3, 1, 2)
            )

            gradients = (
                gradients.detach()
                .float()
                .permute(0, 3, 1, 2)
            )

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            raw_cam = torch.relu(
                (weights * activation).sum(
                    dim=1,
                    keepdim=True
                )
            )

            assert torch.isfinite(raw_cam).all()

            # Preserve the original spatial resolution.

            native_cam = (
                raw_cam[0, 0]
                .cpu()
                .numpy()
            )

            # Resize for image visualization.

            resized_cam = F.interpolate(
                raw_cam,
                size=image_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False
            )[0, 0]

            cam_min = resized_cam.min()
            cam_max = resized_cam.max()

            degenerate = bool(
                (cam_max - cam_min).item() <= 1e-8
            )

            if degenerate:

                normalized_cam = torch.zeros_like(
                    resized_cam
                )

            else:

                normalized_cam = (
                    (resized_cam - cam_min)
                    /
                    (cam_max - cam_min)
                )

            heatmap = (
                normalized_cam.cpu().numpy()
            )

            assert np.isfinite(heatmap).all()

            return {
                "heatmap": heatmap,
                "native_cam": native_cam,
                "predicted_class": predicted_class,
                "target_class": target_class,
                "predicted_probability": float(
                    probabilities[
                        0, predicted_class
                    ].item()
                ),
                "target_probability": float(
                    probabilities[
                        0, target_class
                    ].item()
                ),
                "probabilities": (
                    probabilities[0].cpu().numpy()
                ),
                "activation_shape": tuple(
                    activation.shape
                ),
                "gradient_shape": tuple(
                    gradients.shape
                ),
                "degenerate_heatmap": degenerate
            }

        finally:

            self.activation = None

    def close(self):

        self.handle.remove()
        self.activation = None

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()


def prepare_gradcam_image(
    image_path,
    metadata
):

    rgb_image = preprocess_image(
        image_path,
        target_size=metadata["image_size"]
    )

    transform = get_eval_transforms(
        mean=tuple(metadata["mean"]),
        std=tuple(metadata["std"])
    )

    image_tensor = transform(rgb_image)

    return rgb_image, image_tensor


def create_heatmap_overlay(
    rgb_image,
    heatmap,
    alpha=0.40
):

    assert rgb_image.ndim == 3

    assert heatmap.shape == rgb_image.shape[:2]

    assert 0 <= alpha <= 1

    heatmap = np.clip(
        heatmap,
        0,
        1
    )

    colored_heatmap = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Apply stronger blending only to activated regions.

    strength = (
        alpha * heatmap[..., None]
    )

    overlay = (
        rgb_image.astype(np.float32)
        * (1 - strength)
        +
        colored_heatmap.astype(np.float32)
        * strength
    )

    return np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)
