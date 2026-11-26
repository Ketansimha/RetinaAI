
from pathlib import Path
import random
import json

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# --------------------------------------------------
# 2. Device selection
# --------------------------------------------------

def get_device(device_name="auto"):

    if device_name == "auto":

        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    device = torch.device(device_name)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA was requested but is unavailable."
        )

    return device


# --------------------------------------------------
# 3. Classification metrics
# --------------------------------------------------

def calculate_metrics(
    targets,
    predictions,
    num_classes=9
):

    labels = list(range(num_classes))

    return {

        "accuracy": float(
            accuracy_score(
                targets,
                predictions
            )
        ),

        "macro_precision": float(
            precision_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0
            )
        )
    }


# --------------------------------------------------
# 4. Early stopping
# --------------------------------------------------

class EarlyStopping:

    def __init__(
        self,
        patience=5,
        min_delta=0.0001
    ):

        self.patience = patience

        self.min_delta = min_delta

        self.best_score = float("-inf")

        self.counter = 0

        self.should_stop = False


    def __call__(self, score):

        improved = (
            score
            > self.best_score + self.min_delta
        )

        if improved:

            self.best_score = score

            self.counter = 0

        else:

            self.counter += 1

            if self.counter >= self.patience:

                self.should_stop = True

        return improved


# --------------------------------------------------
# 5. Save model checkpoint
# --------------------------------------------------

def save_checkpoint(
    checkpoint,
    output_path
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(output_path)


# --------------------------------------------------
# 6. Save JSON reports
# --------------------------------------------------

def save_json(data, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )
