
from pathlib import Path

import torch

from torch.utils.data import DataLoader

from src.dataset import RetinalDataset

from src.preprocessing import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_SEED = 42


# --------------------------------------------------
# Create configurable DataLoaders
# --------------------------------------------------

def create_dataloaders(
    batch_size=8,
    num_workers=0,
    project_root=PROJECT_ROOT,
    image_size=IMAGE_SIZE,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    augment=True,
    random_seed=RANDOM_SEED
):

    project_root = Path(project_root)

    split_dir = (
        project_root / "data" / "splits"
    )

    common_config = {
        "project_root": project_root,
        "image_size": image_size,
        "mean": mean,
        "std": std
    }

    train_dataset = RetinalDataset(
        csv_file=split_dir / "train.csv",
        training=True,
        augment=augment,
        **common_config
    )

    val_dataset = RetinalDataset(
        csv_file=split_dir / "validation.csv",
        training=False,
        **common_config
    )

    test_dataset = RetinalDataset(
        csv_file=split_dir / "test.csv",
        training=False,
        **common_config
    )

    generator = torch.Generator()

    generator.manual_seed(random_seed)

    pin_memory = torch.cuda.is_available()

    loader_config = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_config
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_config
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_config
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )
