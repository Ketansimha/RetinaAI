
import torch
import torch.nn as nn
import timm


# --------------------------------------------------
# 1. Model configuration
# --------------------------------------------------

NUM_CLASSES = 9

MODEL_NAMES = {
    "mobilenetv2": "mobilenetv2_100",
    "inceptionv3": "inception_v3",
    "resnet50": "resnet50",
    "vit": "vit_base_patch16_224",
    "swin_tiny": "swin_tiny_patch4_window7_224"
}


# --------------------------------------------------
# 2. Custom CNN baseline
# --------------------------------------------------

class CustomCNN(nn.Module):

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        dropout=0.3
    ):

        super().__init__()

        self.features = nn.Sequential(

            # Convolution block 1
            nn.Conv2d(
                3, 32,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolution block 2
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolution block 3
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolution block 4
            nn.Conv2d(
                128, 256,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256, 128),

            nn.ReLU(inplace=True),

            nn.Dropout(dropout),

            nn.Linear(
                128,
                num_classes
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


# --------------------------------------------------
# 3. Common model factory
# --------------------------------------------------

def create_model(
    model_name,
    num_classes=NUM_CLASSES,
    pretrained=True,
    dropout=0.3
):

    model_name = model_name.lower()

    if model_name == "custom_cnn":

        return CustomCNN(
            num_classes=num_classes,
            dropout=dropout
        )

    if model_name not in MODEL_NAMES:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    model = timm.create_model(

        MODEL_NAMES[model_name],

        pretrained=pretrained,

        num_classes=num_classes,

        drop_rate=dropout
    )

    return model


# --------------------------------------------------
# 4. Model input resolution
# --------------------------------------------------

def get_input_size(model_name):

    if model_name.lower() == "inceptionv3":

        return 299

    return 224


# --------------------------------------------------
# 5. Count model parameters
# --------------------------------------------------

def count_parameters(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters
    }


# --------------------------------------------------
# 6. Supported model names
# --------------------------------------------------

def get_supported_models():

    return [
        "custom_cnn",
        "mobilenetv2",
        "inceptionv3",
        "resnet50",
        "vit",
        "swin_tiny"
    ]
