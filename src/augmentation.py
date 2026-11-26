
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD
)


# --------------------------------------------------
# Training transformations
# --------------------------------------------------

def get_train_transforms(
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    augment=True
):

    transform_list = [
        transforms.ToPILImage()
    ]

    if augment:

        transform_list.extend([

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
            )
        ])

    transform_list.extend([

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    return transforms.Compose(
        transform_list
    )


# --------------------------------------------------
# Validation and testing transformations
# --------------------------------------------------

def get_eval_transforms(
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD
):

    return transforms.Compose([

        transforms.ToPILImage(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])
