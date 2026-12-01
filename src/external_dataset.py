
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

from src.preprocessing import preprocess_image
from src.augmentation import get_eval_transforms


class ExternalRetinalDataset(Dataset):

    def __init__(
        self,
        csv_file,
        image_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ):

        self.df = pd.read_csv(
            csv_file
        ).reset_index(drop=True)

        self.image_size = int(image_size)

        self.transform = get_eval_transforms(
            mean=tuple(mean),
            std=tuple(std)
        )

        required_columns = {
            "image_path",
            "filename",
            "label",
            "class_name",
            "patient_id",
            "group_id"
        }

        assert required_columns.issubset(
            self.df.columns
        )

        assert self.df["filename"].is_unique

        assert self.df["label"].between(
            0, 8
        ).all()

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = Path(row["image_path"])

        image = preprocess_image(
            image_path,
            target_size=self.image_size
        )

        image = self.transform(image)

        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return image, label


def create_external_loader(
    csv_file,
    metadata,
    batch_size=16,
    num_workers=2
):

    dataset = ExternalRetinalDataset(
        csv_file=csv_file,
        image_size=metadata["image_size"],
        mean=metadata["mean"],
        std=metadata["std"]
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    return loader
