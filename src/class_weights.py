
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from sklearn.utils.class_weight import compute_class_weight


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT / "data" / "splits" / "train.csv"
)

CONFIG_DIR = PROJECT_ROOT / "configs"


def calculate_class_weights():

    df = pd.read_csv(TRAIN_FILE)

    labels = df["label"].to_numpy()

    classes = np.sort(
        df["label"].unique()
    )

    assert np.array_equal(
        classes,
        np.arange(len(classes))
    ), "Class labels must be contiguous."

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


if __name__ == "__main__":

    weights = calculate_class_weights()

    with open(
        CONFIG_DIR / "class_mapping.json",
        "r",
        encoding="utf-8"
    ) as file:

        class_mapping = json.load(file)

    results = {}

    print("=" * 60)
    print("TRAINING CLASS WEIGHTS")
    print("=" * 60)

    for name, label in sorted(
        class_mapping.items(),
        key=lambda item: item[1]
    ):

        weight = float(weights[label])

        results[name] = weight

        print(
            f"{label}: {name:<25} {weight:.4f}"
        )

    with open(
        CONFIG_DIR / "class_weights.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nWeight tensor:", weights)

    print("\nClass weights saved successfully!")
