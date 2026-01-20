"""
Dice Coefficient Metrics for 3D Brain Tumor Segmentation

This module implements Dice similarity coefficient computation for evaluating
brain tumor segmentation performance on BraTS datasets.
"""

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


class DiceMetrics:
    """
    Computes Dice coefficient for brain tumor segmentation.

    Supports per-region evaluation for:
    - WT (Whole Tumor): labels {1, 2, 4}
    - TC (Tumor Core): labels {1, 4}
    - ET (Enhancing Tumor): label {4}
    """

    def __init__(self, smooth: float = 1e-5) -> None:
        """
        Initialize Dice metrics calculator.

        Args:
            smooth: Smoothing factor to avoid division by zero
        """
        self.smooth = smooth

    def compute_dice(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> float:
        """
        Compute Dice coefficient for binary segmentation.

        Args:
            pred: Predicted binary mask (B, H, W, D) or (H, W, D)
            target: Ground truth binary mask (B, H, W, D) or (H, W, D)

        Returns:
            Dice coefficient in range [0, 1], where 1 is perfect overlap
        """
        # Remove batch dimension if present
        if pred.dim() == 4:
            pred = pred.flatten()
        else:
            pred = pred.flatten()

        if target.dim() == 4:
            target = target.flatten()
        else:
            target = target.flatten()

        # Compute intersection and union
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()

        # Dice coefficient
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return dice.item()

    def compute_per_region_dice(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute Dice coefficient for WT, TC, and ET regions.

        Args:
            pred: Predicted segmentation logits (B, C, H, W, D) or (B, H, W, D)
                   Values should be 0-3 for {bg, WT, TC, ET}
            target: Ground truth segmentation (B, H, W, D)
                     Values are 0-3 for {bg, WT, TC, ET}

        Returns:
            Dictionary with dice_wt, dice_tc, dice_et, and dice_mean
        """
        # Handle both logits (B, C, ...) and class predictions (B, ...)
        if pred.dim() == 5:
            # Convert logits to class predictions
            pred = pred.argmax(dim=1)

        # Ensure target is integer type
        target = target.long()

        # Compute WT (Whole Tumor): labels {1, 2, 3} -> {1, 1, 1}
        wt_pred = (pred > 0).float()
        wt_target = (target > 0).float()
        dice_wt = self.compute_dice(wt_pred, wt_target)

        # Compute TC (Tumor Core): labels {1, 3} -> {1, 1}
        tc_pred = ((pred == 1) | (pred == 3)).float()
        tc_target = ((target == 1) | (target == 3)).float()
        dice_tc = self.compute_dice(tc_pred, tc_target)

        # Compute ET (Enhancing Tumor): label {3}
        et_pred = (pred == 3).float()
        et_target = (target == 3).float()
        dice_et = self.compute_dice(et_pred, et_target)

        # Mean Dice
        dice_mean = (dice_wt + dice_tc + dice_et) / 3.0

        return {
            "dice_wt": dice_wt,
            "dice_tc": dice_tc,
            "dice_et": dice_et,
            "dice_mean": dice_mean,
        }


def compute_dice(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-5,
) -> float:
    """
    Functional interface for computing Dice coefficient.

    Args:
        pred: Predicted binary mask
        target: Ground truth binary mask
        smooth: Smoothing factor

    Returns:
        Dice coefficient
    """
    metrics = DiceMetrics(smooth=smooth)
    return metrics.compute_dice(pred, target)


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """
    Compute Dice loss for training.

    Args:
        pred: Predicted logits (B, C, H, W, D)
        target: Ground truth labels (B, H, W, D)
        smooth: Smoothing factor

    Returns:
        Dice loss tensor (1 - Dice)
    """
    # Apply softmax to get probabilities
    pred_softmax = F.softmax(pred, dim=1)

    batch_size = pred.shape[0]
    num_classes = pred.shape[1]
    dice_sum = 0.0

    # Compute Dice for each class (excluding background)
    for class_idx in range(1, num_classes):
        # Convert to binary for current class
        pred_class = pred_softmax[:, class_idx, ...].contiguous().view(batch_size, -1)
        target_class = (target == class_idx).float().view(batch_size, -1)

        # Compute Dice
        intersection = (pred_class * target_class).sum(dim=1)
        union = pred_class.sum(dim=1) + target_class.sum(dim=1)

        # Dice loss for this class
        dice_class = (2.0 * intersection + smooth) / (union + smooth)
        dice_sum += dice_class.mean()

    # Average Dice over all classes (excluding background)
    num_foreground_classes = num_classes - 1
    mean_dice = dice_sum / num_foreground_classes

    # Dice loss
    loss = 1.0 - mean_dice

    return loss
