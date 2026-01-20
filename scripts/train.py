"""Training script for 3D brain tumor segmentation."""

import os
from pathlib import Path

import pytorch_lightning as L
import torch
from torch.utils.data import DataLoader

from src.data.dataset import BraTS2023Dataset, get_dataloader
from src.data.transforms import get_train_transforms
from src.models.unet3d import UNet3D
from src.training.trainer import UNet3DLightningModule


def train(config_path: str = "experiments/configs/mvp.yaml") -> None:
    """
    Main training function.

    Args:
        config_path: Path to training configuration file
    """
    # Default configuration (can be overridden by config file)
    config = {
        "data": {
            "root_dir": "data/BraTS2023",
            "batch_size": 2,
            "num_workers": 0,  # Use 0 on Mac to avoid multiprocessing issues
            "patch_size": 128,
        },
        "model": {
            "in_channels": 4,
            "out_channels": 3,
            "init_features": 32,
        },
        "training": {
            "learning_rate": 1e-3,
            "max_epochs": 10,
            "gradient_clip_val": 1.0,
            "accumulate_grad_batches": 1,
        },
        "checkpoint": {
            "dir": "experiments/checkpoints",
            "save_top_k": 3,
        },
        "logging": {
            "log_dir": "experiments/logs",
        },
        "trainer": {
            "accelerator": "auto",  # auto-detect GPU/CPU/MPS
            "devices": 1,
            "precision": "16-mixed",  # Use mixed precision if available
            "max_epochs": 10,
        },
    }

    # TODO: Load from config file if exists
    # For now, use default config

    # Set random seed for reproducibility
    L.seed_everything(42)
    torch.manual_seed(42)

    # Create model
    model = UNet3D(
        in_channels=config["model"]["in_channels"],
        out_channels=config["model"]["out_channels"],
        init_features=config["model"]["init_features"],
    )

    print(f"Model created with {model.get_num_params()} parameters")

    # Create data loaders
    train_dataset = BraTS2023Dataset(
        root_dir=config["data"]["root_dir"],
        split="train",
        transform=get_train_transforms(p=0.5),
        patch_size=config["data"]["patch_size"],
    )

    val_dataset = BraTS2023Dataset(
        root_dir=config["data"]["root_dir"],
        split="val",  # TODO: Need to implement val split logic
        transform=None,
        patch_size=config["data"]["patch_size"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        pin_memory=False,  # Disable on Mac
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        pin_memory=False,
    )

    # Create Lightning module
    lightning_module = UNet3DLightningModule(
        model=model,
        learning_rate=config["training"]["learning_rate"],
        checkpoint_dir=config["checkpoint"]["dir"],
    )

    # Create trainer
    checkpoint_callback = L.ModelCheckpoint(
        dirpath=config["checkpoint"]["dir"],
        filename="checkpoint-{epoch:02d}-{val_dice_mean:.4f}",
        save_top_k=config["checkpoint"]["save_top_k"],
        monitor="val_dice_mean",
        mode="max",
        save_last=True,
    )

    early_stop_callback = L.EarlyStopping(
        monitor="val_loss",
        patience=config["trainer"].get("early_stopping_patience", 5),
        mode="min",
    )

    logger = L.TensorBoardLogger(
        save_dir=config["logging"]["log_dir"],
        default_logger="tensorboard",
    )

    trainer = L.Trainer(
        accelerator=config["trainer"]["accelerator"],
        devices=config["trainer"]["devices"],
        max_epochs=config["trainer"]["max_epochs"],
        precision=config["trainer"].get("precision", "32-true"),
        gradient_clip_val=config["training"]["gradient_clip_val"],
        accumulate_grad_batches=config["training"]["accumulate_grad_batches"],
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        log_every_n_steps=10,
    )

    # Train model
    trainer.fit(lightning_module, train_loader, val_loader)


if __name__ == "__main__":
    train()
