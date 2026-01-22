"""PyTorch Lightning trainer for 3D brain tumor segmentation."""

from pathlib import Path
from typing import Any, cast

import pytorch_lightning as L
import torch
import torch.nn as nn

from src.metrics.dice import DiceMetrics
from src.metrics.hausdorff import HD95Metrics
from src.training.losses import combined_loss
from src.utils.checkpoint import save_checkpoint, save_best_model


class UNet3DLightningModule(L.LightningModule):
    """
    PyTorch Lightning module for 3D U-Net training.

    Handles training loop, validation, checkpointing, and logging.
    """

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        optimizer: str = "Adam",
        weight_decay: float = 1e-5,
        dice_weight: float = 1.0,
        ce_weight: float = 0.5,
        checkpoint_dir: str = "experiments/checkpoints",
        scheduler_patience: int = 3,
    ) -> None:
        """
        Initialize Lightning module.

        Args:
            model: 3D U-Net model
            learning_rate: Initial learning rate
            optimizer: Optimizer name ('Adam' or 'AdamW')
            weight_decay: Weight decay for optimizer
            dice_weight: Weight for Dice loss component
            ce_weight: Weight for CE loss component
            checkpoint_dir: Directory to save checkpoints
            scheduler_patience: Patience for ReduceLROnPlateau
        """
        super().__init__()
        self.save_hyperparameters(ignore=["model", "metrics"])

        self.model = model
        self.learning_rate = learning_rate
        self.optimizer_name = optimizer
        self.weight_decay = weight_decay
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.checkpoint_dir = Path(checkpoint_dir)
        self.scheduler_patience = scheduler_patience

        # Metrics
        self.train_metrics = DiceMetrics()
        self.val_metrics = DiceMetrics()
        self.val_hd95_metrics = HD95Metrics(spacing=(1.0, 1.0, 1.0))

        # Loss function
        self.loss_fn = lambda pred, target: combined_loss(pred, target, dice_weight, ce_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(x)

    def training_step(
        self,
        batch: dict,
        batch_idx: int,
    ) -> torch.Tensor:
        """
        Training step.

        Args:
            batch: Batch dictionary with 'image' and 'label'
            batch_idx: Batch index

        Returns:
            Loss tensor
        """
        images = batch["image"]
        labels = batch["label"]

        # Forward pass
        logits = self(images)

        # Compute loss
        loss = self.loss_fn(logits, labels)

        # Log metrics
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log(
            "train_dice",
            self.train_metrics.compute_per_region_dice(logits, labels)["dice_mean"],
            prog_bar=True,
            on_step=True,
            on_epoch=True,
        )

        return loss

    def validation_step(
        self,
        batch: dict,
        batch_idx: int,
    ) -> torch.Tensor:
        """
        Validation step.

        Args:
            batch: Batch dictionary with 'image' and 'label'
            batch_idx: Batch index

        Returns:
            Loss tensor
        """
        images = batch["image"]
        labels = batch["label"]

        # Forward pass
        logits = self(images)

        # Compute loss
        loss = self.loss_fn(logits, labels)

        # Compute metrics
        metrics = self.val_metrics.compute_per_region_dice(logits, labels)
        hd95_metrics = self.val_hd95_metrics.compute_per_region_hd95(logits, labels)

        # Log metrics
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log(
            "val_dice_wt",
            metrics["dice_wt"],
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val_dice_tc",
            metrics["dice_tc"],
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val_dice_et",
            metrics["dice_et"],
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val_dice_mean",
            metrics["dice_mean"],
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Log HD95 metrics
        self.log(
            "val_hd95_wt",
            hd95_metrics["hd95_wt"],
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val_hd95_tc",
            hd95_metrics["hd95_tc"],
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val_hd95_et",
            hd95_metrics["hd95_et"],
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val_hd95_mean",
            hd95_metrics["hd95_mean"],
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        return loss

    def on_validation_epoch_end(self) -> None:
        """Called at the end of validation epoch."""
        dice_mean = self.trainer.callback_metrics.get("val_dice_mean", torch.tensor(0.0))

        if isinstance(dice_mean, torch.Tensor):
            dice_mean = dice_mean.item()

        save_best_model(
            self.model,
            dice_mean,
            "dice_mean",
            str(self.checkpoint_dir / "best"),
        )

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Configure optimizer."""
        if self.optimizer_name == "Adam":
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        elif self.optimizer_name == "AdamW":
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

        return optimizer

    def on_train_epoch_end(self) -> None:
        """Save checkpoint at end of each epoch."""
        train_loss = self.trainer.callback_metrics.get("train_loss_epoch", None)
        train_dice = self.trainer.callback_metrics.get("train_dice_epoch", None)

        if train_loss is None or train_dice is None:
            return

        if isinstance(train_loss, torch.Tensor):
            train_loss = train_loss.item()
        if isinstance(train_dice, torch.Tensor):
            train_dice = train_dice.item()

        lightning_optimizer = self.optimizers()
        if isinstance(lightning_optimizer, list):
            lightning_optimizer = lightning_optimizer[0]

        underlying_optimizer = cast(
            torch.optim.Optimizer,
            getattr(lightning_optimizer, "optimizer", lightning_optimizer),
        )

        save_checkpoint(
            self.model,
            underlying_optimizer,
            self.current_epoch,
            train_loss,
            {"train_dice": train_dice},
            str(self.checkpoint_dir),
        )
