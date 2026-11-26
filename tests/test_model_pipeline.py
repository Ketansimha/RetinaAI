
import gc

import torch
import timm

from src.model import (
    create_model,
    get_input_size,
    get_supported_models
)

from src.dataloader import create_dataloaders

from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD
)


def main():

    print("=" * 60)
    print("MODEL AND DATA PIPELINE INTEGRATION TEST")
    print("=" * 60)

    torch.set_num_threads(4)

    for model_name in get_supported_models():

        print("\n" + "-" * 60)
        print("Testing:", model_name)

        model = create_model(
            model_name=model_name,
            num_classes=9,
            pretrained=False
        )

        model.eval()

        image_size = get_input_size(model_name)

        if model_name == "custom_cnn":

            mean = IMAGENET_MEAN
            std = IMAGENET_STD

        else:

            config = timm.data.resolve_model_data_config(
                model
            )

            mean = config["mean"]
            std = config["std"]

        train_loader, val_loader, test_loader = (
            create_dataloaders(
                batch_size=2,
                num_workers=0,
                image_size=image_size,
                mean=mean,
                std=std
            )
        )

        images, labels = next(
            iter(val_loader)
        )

        assert images.shape == (
            2, 3, image_size, image_size
        )

        assert labels.shape == (2,)

        with torch.inference_mode():

            outputs = model(images)

        assert outputs.shape == (2, 9)

        assert torch.isfinite(outputs).all()

        print("Input size:", image_size)
        print("Normalization mean:", mean)
        print("Normalization std:", std)
        print("Image batch:", images.shape)
        print("Output batch:", outputs.shape)

        print("Integration test: PASSED")

        del model
        del images
        del labels
        del outputs
        del train_loader
        del val_loader
        del test_loader

        gc.collect()

    print("\n" + "=" * 60)

    print("ALL MODEL PIPELINE CHECKS PASSED!")

    print("=" * 60)


if __name__ == "__main__":

    main()
