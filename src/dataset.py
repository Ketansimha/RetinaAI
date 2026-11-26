
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import Dataset

from src.preprocessing import preprocess_image

from src.augmentation import (
    get_train_transforms,
    get_eval_transforms
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------
# 1. Custom retinal dataset
# --------------------------------------------------

class RetinalDataset(Dataset):

    def __init__(
        self,
        csv_file,
        project_root=PROJECT_ROOT,
        training=False
    ):

        self.project_root = Path(project_root)

        self.csv_file = Path(csv_file)

        self.df = pd.read_csv(self.csv_file)

        self.training = training

        required_columns = {
            "image_path",
            "label",
            "class_name"
        }

        if not required_columns.issubset(
            self.df.columns
        ):

            raise ValueError(
                "Required dataset columns are missing."
            )

        if training:

            self.transform = get_train_transforms()

        else:

            self.transform = get_eval_transforms()


    # --------------------------------------------------
    # 2. Return dataset size
    # --------------------------------------------------

    def __len__(self):

        return len(self.df)


    # --------------------------------------------------
    # 3. Load individual image
    # --------------------------------------------------

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = (
            self.project_root
            / row["image_path"]
        )

        label = int(row["label"])

        # Apply deterministic preprocessing
        image = preprocess_image(image_path)

        # Apply training or evaluation transformations
        image = self.transform(image)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label
