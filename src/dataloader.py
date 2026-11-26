
from pathlib import Path

import torch

from torch.utils.data import DataLoader

from src.dataset import RetinalDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"

RANDOM_SEED = 42


# --------------------------------------------------
# Create DataLoaders
# --------------------------------------------------

def create_dataloaders(
    batch_size=8,
    num_workers=0,
    project_root=PROJECT_ROOT
):

    project_root = Path(project_root)

    split_dir = (
        project_root / "data" / "splits"
    )

    train_dataset = RetinalDataset(
        csv_file=split_dir / "train.csv",
        project_root=project_root,
        training=True
    )

    val_dataset = RetinalDataset(
        csv_file=split_dir / "validation.csv",
        project_root=project_root,
        training=False
    )

    test_dataset = RetinalDataset(
        csv_file=split_dir / "test.csv",
        project_root=project_root,
        training=False
    )

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )
