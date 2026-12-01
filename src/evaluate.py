
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torch.serialization import safe_globals
from numpy._core.multiarray import _reconstruct

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    cohen_kappa_score,
    matthews_corrcoef
)

from src.model import create_model
from src.dataset import RetinalDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

NUM_CLASSES = 9

LABELS = list(range(NUM_CLASSES))

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

ALLOWED_GLOBALS = [
    _reconstruct,
    np.ndarray,
    np.dtype,
    type(np.dtype("uint32")),
    type(np.dtype("int64")),
    type(np.dtype("float32")),
    type(np.dtype("float64"))
]


# --------------------------------------------------
# 1. Load experiment metadata
# --------------------------------------------------

def load_experiment_metadata(result_dir):

    config_path = (
        Path(result_dir) / "experiment_config.json"
    )

    with open(config_path, encoding="utf-8") as file:

        metadata = json.load(file)

    assert metadata["smoke_test"] is False

    assert metadata["config"]["model"]["num_classes"] == 9

    assert sorted(
        metadata["class_mapping"].values()
    ) == LABELS

    return metadata


# --------------------------------------------------
# 2. Load trained model
# --------------------------------------------------

def load_evaluation_model(
    checkpoint_path,
    metadata,
    expected_epoch=None,
    device=DEVICE
):

    model_config = metadata["config"]["model"]

    model = create_model(
        model_name=model_config["name"],
        num_classes=model_config["num_classes"],
        pretrained=False,
        dropout=model_config["dropout"]
    )

    with safe_globals(ALLOWED_GLOBALS):

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

    assert checkpoint["model_name"] == model_config["name"]

    assert checkpoint["num_classes"] == NUM_CLASSES

    if expected_epoch is not None:

        assert checkpoint["epoch"] == expected_epoch

    assert checkpoint["metadata"]["class_mapping"] == (
        metadata["class_mapping"]
    )

    for key in ["image_size", "mean", "std"]:

        assert checkpoint["metadata"][key] == metadata[key]

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    del checkpoint
    gc.collect()

    model = model.to(device)

    model.eval()

    return model


# --------------------------------------------------
# 3. Create deterministic evaluation loader
# --------------------------------------------------

def create_evaluation_loader(
    metadata,
    split="validation",
    project_root=PROJECT_ROOT,
    num_workers=2
):

    if split not in ["validation", "test"]:

        raise ValueError(
            "Only validation and test splits are supported"
        )

    project_root = Path(project_root)

    csv_file = (
        project_root / "data/splits" / f"{split}.csv"
    )

    dataset = RetinalDataset(
        csv_file=csv_file,
        project_root=project_root,
        training=False,
        augment=False,
        image_size=metadata["image_size"],
        mean=tuple(metadata["mean"]),
        std=tuple(metadata["std"])
    )

    expected_count = (
        649 if split == "validation" else 655
    )

    assert len(dataset) == expected_count

    assert sorted(
        dataset.df["label"].unique().tolist()
    ) == LABELS

    mapped_labels = dataset.df["class_name"].map(
        metadata["class_mapping"]
    )

    assert np.array_equal(
        mapped_labels.to_numpy(),
        dataset.df["label"].to_numpy()
    )

    return DataLoader(
        dataset,
        batch_size=metadata["config"]["data"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=num_workers > 0
    )


# --------------------------------------------------
# 4. Run model inference
# --------------------------------------------------

def run_inference(
    model,
    loader,
    use_amp=True,
    device=DEVICE
):

    model.eval()

    true_labels = []
    predicted_labels = []
    probabilities = []

    total_loss = 0.0
    total_samples = 0

    amp_enabled = (
        use_amp and device.type == "cuda"
    )

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            with torch.autocast(
                device_type=device.type,
                enabled=amp_enabled
            ):

                logits = model(images)

                loss = F.cross_entropy(
                    logits,
                    labels
                )

            assert logits.shape == (
                labels.size(0),
                NUM_CLASSES
            )

            assert torch.isfinite(logits).all()

            assert torch.isfinite(loss)

            probs = torch.softmax(
                logits.float(),
                dim=1
            )

            predictions = probs.argmax(dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            true_labels.append(
                labels.cpu().numpy()
            )

            predicted_labels.append(
                predictions.cpu().numpy()
            )

            probabilities.append(
                probs.cpu().numpy()
            )

    y_true = np.concatenate(true_labels)

    y_pred = np.concatenate(predicted_labels)

    y_prob = np.concatenate(probabilities)

    assert total_samples == len(loader.dataset)

    assert len(y_true) == total_samples

    assert y_prob.shape == (
        total_samples,
        NUM_CLASSES
    )

    assert np.isfinite(y_prob).all()

    assert np.allclose(
        y_prob.sum(axis=1),
        1.0,
        atol=1e-6
    )

    assert np.array_equal(
        y_true,
        loader.dataset.df["label"].to_numpy()
    )

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "loss": total_loss / total_samples,
        "samples": total_samples
    }


# --------------------------------------------------
# 5. Calculate evaluation metrics
# --------------------------------------------------

def calculate_metrics(outputs):

    y_true = outputs["y_true"]
    y_pred = outputs["y_pred"]
    y_prob = outputs["y_prob"]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    assert cm.sum() == outputs["samples"]

    tp = np.diag(cm)

    fp = cm.sum(axis=0) - tp

    fn = cm.sum(axis=1) - tp

    tn = cm.sum() - tp - fp - fn

    specificity = np.divide(
        tn,
        tn + fp,
        out=np.zeros(NUM_CLASSES, dtype=float),
        where=(tn + fp) != 0
    )

    metrics = {
        "samples": outputs["samples"],

        "loss": outputs["loss"],

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "macro_precision": precision_score(
            y_true, y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true, y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true, y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true, y_pred,
            labels=LABELS,
            average="weighted",
            zero_division=0
        ),

        "macro_specificity": specificity.mean(),

        "macro_roc_auc": roc_auc_score(
            y_true,
            y_prob,
            labels=LABELS,
            multi_class="ovr",
            average="macro"
        ),

        "cohen_kappa": cohen_kappa_score(
            y_true, y_pred
        ),

        "mcc": matthews_corrcoef(
            y_true, y_pred
        )
    }

    return metrics


# --------------------------------------------------
# 6. Generate class-wise classification report
# --------------------------------------------------

def generate_classification_report(
    outputs,
    class_mapping
):

    class_names = [
        name
        for name, label in sorted(
            class_mapping.items(),
            key=lambda item: item[1]
        )
    ]

    report = classification_report(
        outputs["y_true"],
        outputs["y_pred"],
        labels=LABELS,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    return pd.DataFrame(report).transpose()


# --------------------------------------------------
# 7. Evaluate one trained experiment
# --------------------------------------------------

def evaluate_experiment(
    checkpoint_path,
    result_dir,
    expected_epoch,
    split="validation",
    project_root=PROJECT_ROOT,
    num_workers=2
):

    metadata = load_experiment_metadata(
        result_dir
    )

    model = load_evaluation_model(
        checkpoint_path,
        metadata,
        expected_epoch=expected_epoch
    )

    loader = create_evaluation_loader(
        metadata,
        split=split,
        project_root=project_root,
        num_workers=num_workers
    )

    outputs = run_inference(
        model,
        loader,
        use_amp=metadata["config"]["training"][
            "mixed_precision"
        ]
    )

    metrics = calculate_metrics(outputs)

    report = generate_classification_report(
        outputs,
        metadata["class_mapping"]
    )

    del model, loader

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    return {
        "metadata": metadata,
        "metrics": metrics,
        "outputs": outputs,
        "classification_report": report
    }
