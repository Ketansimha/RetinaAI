import random
import numpy as np
from pathlib import Path
import argparse
import json
import time

import yaml
import pandas as pd
import torch
import torch.nn as nn
import timm

from tqdm import tqdm

from src.model import (
    create_model,
    get_input_size,
    count_parameters
)

from src.dataloader import create_dataloaders

from src.class_weights import calculate_class_weights

from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD
)

from src.training_utils import (
    set_seed,
    get_device,
    calculate_metrics,
    EarlyStopping,
    save_checkpoint,
    save_json
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------
# 1. Execute one training or validation epoch
# --------------------------------------------------

def run_epoch(
    model,
    loader,
    criterion,
    device,
    num_classes=9,
    optimizer=None,
    scaler=None,
    use_amp=False,
    max_batches=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_loss_weight = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    description = (
        "Training" if training else "Validation"
    )

    progress = tqdm(
        loader,
        desc=description,
        leave=False
    )

    for batch_index, (images, labels) in enumerate(progress):

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                enabled=use_amp
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if training:

                if use_amp:

                    scaler.scale(loss).backward()

                    scaler.step(optimizer)

                    scaler.update()

                else:

                    loss.backward()

                    optimizer.step()

        predictions = outputs.argmax(dim=1)

        batch_size = labels.size(0)

        # Correct aggregation for weighted cross-entropy
        if criterion.weight is not None:

            loss_weight = (
                criterion.weight[labels]
                .sum()
                .item()
            )

        else:

            loss_weight = batch_size

        total_loss += (
            loss.item() * loss_weight
        )

        total_loss_weight += loss_weight

        total_samples += batch_size

        all_targets.extend(
            labels.detach().cpu().tolist()
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

        if (
            max_batches is not None
            and batch_index + 1 >= max_batches
        ):

            break

    if total_samples == 0:

        raise RuntimeError(
            "No samples processed."
        )

    metrics = calculate_metrics(
        all_targets,
        all_predictions,
        num_classes=num_classes
    )

    metrics["loss"] = (
        total_loss / total_loss_weight
    )

    metrics["samples"] = total_samples

    return metrics


# --------------------------------------------------
# 2. Main model training
# --------------------------------------------------

def train_model(
    config,
    smoke_test=False,
    resume=False
):
    model_config = config["model"]

    data_config = config["data"]

    training_config = config["training"]

    scheduler_config = config["scheduler"]

    early_config = config["early_stopping"]

    experiment_name = config["experiment_name"]

    if smoke_test:

        experiment_name += "_smoke_test"

    model_name = model_config["name"]

    num_classes = model_config["num_classes"]

    seed = training_config["random_seed"]

    set_seed(seed)

    device = get_device(
        training_config["device"]
    )

    # Avoid excessive CPU load locally
    if device.type == "cpu":

        torch.set_num_threads(4)

        if not smoke_test:

            raise RuntimeError(
                "Full CPU training is disabled. "
                "Use a cloud GPU or --smoke-test."
            )

    use_amp = (
        training_config["mixed_precision"]
        and device.type == "cuda"
    )

    print("=" * 60)
    print("RETINAL MODEL TRAINING")
    print("=" * 60)

    print("Experiment:", experiment_name)
    print("Model:", model_name)
    print("Device:", device)
    print("Mixed precision:", use_amp)
    print("Smoke test:", smoke_test)

    # Create model
    model = create_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=(
    model_config["pretrained"]
    and not smoke_test
    and not resume
),
        dropout=model_config["dropout"]
    ).to(device)

    parameters = count_parameters(model)

    print(
        "Model parameters:",
        f"{parameters['total_parameters']:,}"
    )

    # Model-specific preprocessing
    image_size = get_input_size(model_name)

    if model_name == "custom_cnn":

        mean = IMAGENET_MEAN

        std = IMAGENET_STD

    else:

        model_data_config = (
            timm.data.resolve_model_data_config(
                model
            )
        )

        mean = model_data_config["mean"]

        std = model_data_config["std"]

    # Local smoke test uses a small batch
    batch_size = (
        2
        if smoke_test
        else data_config["batch_size"]
    )

    num_workers = (
        0
        if smoke_test
        else data_config["num_workers"]
    )

    train_loader, val_loader, _ = create_dataloaders(
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        mean=mean,
        std=std,
        augment=data_config["augment"],
        random_seed=seed
    )

    print("Training images:", len(train_loader.dataset))

    print("Validation images:", len(val_loader.dataset))

    # Configure loss function
    class_weights = None

    if training_config["weighted_loss"]:

        class_weights = (
            calculate_class_weights().to(device)
        )

    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=(
            training_config["label_smoothing"]
        )
    )

    # Consistent unweighted validation loss
    val_criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=training_config["learning_rate"],

        weight_decay=(
            training_config["weight_decay"]
        )
    )

    # Scheduler
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=scheduler_config["factor"],
            patience=scheduler_config["patience"],
            min_lr=scheduler_config["min_lr"]
        )
    )

    scaler = torch.amp.GradScaler(
        device.type,
        enabled=use_amp
    )

    early_stopping = EarlyStopping(
        patience=early_config["patience"],
        min_delta=early_config["min_delta"]
    )

    # Output directories
    model_dir = (
        PROJECT_ROOT
        / config["output"]["models_dir"]
        / experiment_name
    )

    results_dir = (
        PROJECT_ROOT
        / config["output"]["results_dir"]
        / experiment_name
    )

    if not smoke_test and not resume and (
        (model_dir / "best_model.pth").exists()
        or (model_dir / "last_model.pth").exists()
    ):  

        raise FileExistsError(
            "Experiment checkpoints already exist. "
            "Choose a new experiment name."
        )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        PROJECT_ROOT / "configs" / "class_mapping.json",
        encoding="utf-8"
    ) as file:

        class_mapping = json.load(file)

    assert len(class_mapping) == num_classes

    metadata = {
        "config": config,
        "class_mapping": class_mapping,
        "image_size": image_size,
        "mean": list(mean),
        "std": list(std),
        "smoke_test": smoke_test,
        "device": str(device)
    }

    save_json(
        metadata,
        results_dir / "experiment_config.json"
    )

    epochs = (
        (2 if resume else 1)
        if smoke_test
        else training_config["epochs"]
    )

    max_batches = (
        2
        if smoke_test
        else None
    )

    history = []

    best_f1 = float("-inf")

    best_epoch = 0

    start_epoch = 1

    # Restore previous training progress
    if resume:

        checkpoint_path = (
            model_dir / "last_model.pth"
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        print("\nRestoring training checkpoint...")

        # Load only checkpoints created by our own project
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        # Verify experiment compatibility
        if checkpoint["metadata"]["config"] != config:

            raise ValueError(
                "Checkpoint configuration does not "
                "match the current experiment."
            )

        if checkpoint["metadata"]["class_mapping"] != class_mapping:

            raise ValueError(
                "Checkpoint class mapping does not match."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        if use_amp:

            scaler.load_state_dict(
                checkpoint["scaler_state_dict"]
            )

        history = checkpoint["history"]

        best_f1 = checkpoint["best_val_f1"]

        best_epoch = checkpoint["best_epoch"]

        start_epoch = checkpoint["epoch"] + 1

        # Restore early stopping state
        early_state = checkpoint["early_stopping_state"]

        early_stopping.best_score = (
            early_state["best_score"]
        )

        early_stopping.counter = (
            early_state["counter"]
        )

        early_stopping.should_stop = (
            early_state["should_stop"]
        )

        # Restore random number generator states
        rng_state = checkpoint["rng_state"]

        random.setstate(
            rng_state["python"]
        )

        np.random.set_state(
            rng_state["numpy"]
        )

        torch.set_rng_state(
            rng_state["torch"]
        )

        if (
            device.type == "cuda"
            and rng_state["cuda"] is not None
        ):

            torch.cuda.set_rng_state_all(
                rng_state["cuda"]
            )

        train_loader.generator.set_state(
            rng_state["dataloader"]
        )

        print("Checkpoint restored successfully!")
        print("Last completed epoch:", checkpoint["epoch"])
        print("Resuming from epoch:", start_epoch)
        print("Previous best F1:", best_f1)
        print("Previous best epoch:", best_epoch)

        if start_epoch > epochs:

            print("All configured epochs are already completed.")
            return

        if early_stopping.should_stop:

            print("Early stopping was already activated.")
            return


    start_time = time.perf_counter()

    # --------------------------------------------------
    # 3. Training loop
    # --------------------------------------------------

    for epoch in range(start_epoch, epochs + 1):

        epoch_start = time.perf_counter()

        learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        print(f"\nEpoch {epoch}/{epochs}")

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=train_criterion,
            device=device,
            num_classes=num_classes,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            max_batches=max_batches
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=val_criterion,
            device=device,
            num_classes=num_classes,
            use_amp=use_amp,
            max_batches=max_batches
        )

        val_f1 = val_metrics["macro_f1"]

        scheduler.step(val_f1)

        record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "epoch_seconds": (
                time.perf_counter() - epoch_start
            )
        }

        for key, value in train_metrics.items():

            record[f"train_{key}"] = value

        for key, value in val_metrics.items():

            record[f"val_{key}"] = value

        history.append(record)

        pd.DataFrame(history).to_csv(
            results_dir / "training_history.csv",
            index=False
        )

        print(
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Train F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        # Save the exact highest validation F1 model
        improved = val_f1 > best_f1

        if improved:

            best_f1 = val_f1

            best_epoch = epoch

        early_stopping(val_f1)

        checkpoint = {

            "epoch": epoch,

            "model_name": model_name,

            "num_classes": num_classes,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "scaler_state_dict":
                scaler.state_dict(),

            "best_val_f1": best_f1,

            "best_epoch": best_epoch,

            "history": history,

           
"metadata": metadata,

"early_stopping_state": {

    "best_score": early_stopping.best_score,

    "counter": early_stopping.counter,

    "should_stop": early_stopping.should_stop
},

"rng_state": {

    "python": random.getstate(),

    "numpy": np.random.get_state(),

    "torch": torch.get_rng_state(),

    "cuda": (
        torch.cuda.get_rng_state_all()
        if device.type == "cuda"
        else None
    ),

    "dataloader": (
        train_loader.generator.get_state()
    )
}

        }

        if improved:

            save_checkpoint(
                checkpoint,
                model_dir / "best_model.pth"
            )

            print("Best model checkpoint saved!")

        save_checkpoint(
            checkpoint,
            model_dir / "last_model.pth"
        )

        print(
            "Early stopping counter:",
            f"{early_stopping.counter}/"
            f"{early_stopping.patience}"
        )

        if early_stopping.should_stop:

            print("Early stopping activated.")

            break

    # --------------------------------------------------
    # 4. Save training summary
    # --------------------------------------------------

    summary = {

        "experiment_name": experiment_name,

        "model": model_name,

        "best_epoch": best_epoch,

        "best_val_macro_f1": best_f1,

        "epochs_completed": len(history),

        "total_training_seconds": (
            time.perf_counter() - start_time
        ),

        "smoke_test": smoke_test
    }

    save_json(
        summary,
        results_dir / "training_summary.json"
    )

    print("\n" + "=" * 60)

    print("TRAINING SUMMARY")

    print("=" * 60)

    print("Experiment:", experiment_name)

    print("Epochs completed:", len(history))

    print("Best epoch:", best_epoch)

    print("Best validation F1:", round(best_f1, 4))

    print("Checkpoints:", model_dir)

    print("Results:", results_dir)

    if smoke_test:

        print(
            "SMOKE TEST ONLY: "
            "Metrics are not research results."
        )

    print("\nTraining completed successfully!")


# --------------------------------------------------
# 5. Command-line interface
# --------------------------------------------------


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/training_config.yaml"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint"
    )

    args = parser.parse_args()

    config_path = (
        PROJECT_ROOT / args.config
    )

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    train_model(
        config,
        smoke_test=args.smoke_test,
        resume=args.resume
    )


if __name__ == "__main__":

    main()
