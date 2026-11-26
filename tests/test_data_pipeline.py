
import torch

from src.dataloader import create_dataloaders

from src.class_weights import calculate_class_weights


def main():

    print("=" * 60)
    print("RETINAL DATA PIPELINE TEST")
    print("=" * 60)

    train_loader, val_loader, test_loader = (
        create_dataloaders(
            batch_size=8,
            num_workers=0
        )
    )

    print("\nDataset sizes:")

    print("Training:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Testing:", len(test_loader.dataset))

    assert len(train_loader.dataset) == 3058
    assert len(val_loader.dataset) == 649
    assert len(test_loader.dataset) == 655

    # Verify training and validation batches
    for name, loader in [
        ("Training", train_loader),
        ("Validation", val_loader)
    ]:

        images, labels = next(iter(loader))

        print(f"\n{name} Batch:")

        print("Image shape:", images.shape)
        print("Label shape:", labels.shape)
        print("Image dtype:", images.dtype)
        print("Label dtype:", labels.dtype)

        assert images.shape == (8, 3, 224, 224)

        assert labels.shape == (8,)

        assert images.dtype == torch.float32

        assert labels.dtype == torch.long

        assert torch.isfinite(images).all()

        assert labels.min() >= 0

        assert labels.max() < 9

        print("Batch verification: PASSED")

    # Verify deterministic validation preprocessing
    image_a, label_a = val_loader.dataset[0]
    image_b, label_b = val_loader.dataset[0]

    assert torch.equal(image_a, image_b)
    assert label_a.item() == label_b.item()

    print("\nValidation determinism: PASSED")

    # Verify class weights
    weights = calculate_class_weights()

    assert weights.shape == (9,)

    assert torch.isfinite(weights).all()

    assert (weights > 0).all()

    print("\nClass weights:", weights)

    print("Class weight verification: PASSED")

    print("\nNumber of batches:")

    print("Training:", len(train_loader))
    print("Validation:", len(val_loader))
    print("Testing:", len(test_loader))

    print("\n" + "=" * 60)
    print("ALL DATA PIPELINE CHECKS PASSED!")
    print("=" * 60)


if __name__ == "__main__":

    main()
