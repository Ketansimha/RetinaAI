
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD
)


# --------------------------------------------------
# 1. Training transformations
# --------------------------------------------------

def get_train_transforms():

    return transforms.Compose([

        transforms.ToPILImage(),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomRotation(
            degrees=10,
            interpolation=InterpolationMode.BILINEAR,
            fill=0
        ),

        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=0.10,
                    contrast=0.10,
                    saturation=0.05,
                    hue=0
                )
            ],
            p=0.5
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


# --------------------------------------------------
# 2. Validation and testing transformations
# --------------------------------------------------

def get_eval_transforms():

    return transforms.Compose([

        transforms.ToPILImage(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])
