
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import Dataset

from src.preprocessing import (
    preprocess_image,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD
)

from src.augmentation import (
    get_train_transforms,
    get_eval_transforms
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RetinalDataset(Dataset):

    def __init__(
        self,
        csv_file,
        project_root=PROJECT_ROOT,
        training=False,
        image_size=IMAGE_SIZE,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        augment=True
    ):

        self.project_root = Path(project_root)

        self.csv_file = Path(csv_file)

        self.df = pd.read_csv(self.csv_file)

        self.training = training

        self.image_size = image_size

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

            self.transform = get_train_transforms(
                mean=mean,
                std=std,
                augment=augment
            )

        else:

            self.transform = get_eval_transforms(
                mean=mean,
                std=std
            )


    def __len__(self):

        return len(self.df)


    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = (
            self.project_root
            / row["image_path"]
        )

        label = int(row["label"])

        image = preprocess_image(
            image_path,
            target_size=self.image_size
        )

        image = self.transform(image)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label
