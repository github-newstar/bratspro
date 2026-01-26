"""
Dice Coefficient Metrics for 3D Brain Tumor Segmentation using MONAI

This module implements Dice similarity coefficient computation for evaluating
brain tumor segmentation performance on BraTS datasets, leveraging MONAI's 
highly optimized implementations.
"""

from typing import Dict, Tuple, Optional

import torch
import torch.nn.functional as F
from monai.metrics import compute_dice as monai_compute_dice
from monai.losses import DiceLoss as MonaiDiceLoss


class DiceMetrics:
    """
    Computes Dice coefficient for brain tumor segmentation using MONAI.

    Supports per-region evaluation for:
    - WT (Whole Tumor): labels {1, 2, 3} or channels
    - TC (Tumor Core): labels {1, 3} or channels
    - ET (Enhancing Tumor): label {3} or channels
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
        Compute Dice coefficient for binary segmentation using MONAI.

        Args:
            pred: Predicted binary mask or probabilities
            target: Ground truth binary mask

        Returns:
            Dice coefficient in range [0, 1]
        """
        # Ensure they are on the same device and float type
        pred = pred.float()
        target = target.float()

        # Reshape to (B, C, H, W, D) if needed for MONAI
        if pred.dim() == 1:
            pred = pred.view(1, 1, -1)
        elif pred.dim() == 4:
            pred = pred.unsqueeze(1)
            
        if target.dim() == 1:
            target = target.view(1, 1, -1)
        elif target.dim() == 4:
            target = target.unsqueeze(1)

        # Use MONAI's compute_dice
        # Note: include_background=True here because we are passing a single-channel binary mask
        dice = monai_compute_dice(
            y_pred=pred, 
            y=target, 
            include_background=True
        )

        # Handle empty masks (MONAI might return NaN if both are empty and smooth is 0)
        # Our tests expect 1.0 for perfect match of empty masks
        res = dice.mean().item()
        if torch.isnan(torch.tensor(res)):
            if target.sum() == 0 and (pred > 0.5).sum() == 0:
                return 1.0
            return 0.0
        return res

    def compute_per_region_dice(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute Dice coefficient for WT, TC, and ET regions using MONAI.

        Args:
            pred: Predicted logits/probs (B, 3, H, W, D) for sigmoid
                   or (B, C, H, W, D) for softmax
            target: Ground truth (B, 3, H, W, D) for sigmoid
                     or (B, H, W, D) for softmax

        Returns:
            Dictionary with dice_wt, dice_tc, dice_et, and dice_mean
        """
        # Case 1: Sigmoid / Multi-label (Target is already one-hot/multi-hot)
        # Assumes channels are [WT, TC, ET]
        if target.dim() == 5 and target.shape[1] == 3:
            # Apply sigmoid and threshold
            pred_mask = (torch.sigmoid(pred) > 0.5).float()
            
            # Use MONAI to compute dice for all 3 channels at once
            dice_scores = monai_compute_dice(
                y_pred=pred_mask,
                y=target.float(),
                include_background=True  # All channels are foreground regions
            )
            
            # Handle NaNs in dice_scores: replace NaN with 0.0 (conservative) or 1.0
            # Here we follow the logic: if metric is NaN, it's likely a bad prediction or empty-empty case handling issue
            # reducing it to 0.0 ensures we don't crash and don't get falsely high scores
            dice_scores = torch.nan_to_num(dice_scores, nan=0.0)
            
            # dice_scores shape is (B, 3)
            dice_per_channel = dice_scores.mean(dim=0)
            
            dice_wt = dice_per_channel[0].item()
            dice_tc = dice_per_channel[1].item()
            dice_et = dice_per_channel[2].item()
            
            dice_mean = dice_per_channel.mean().item()
            
            return {
                "dice_wt": dice_wt,
                "dice_tc": dice_tc,
                "dice_et": dice_et,
                "dice_mean": dice_mean,
            }

        # Case 2: Softmax / Multi-class (Target is integer labels: 0, 1, 2, 3)
        # Handle both logits (B, C, ...) and class predictions (B, ...)
        if pred.dim() == 5:
            pred = pred.argmax(dim=1)

        # Ensure target is long for label processing
        target = target.long()

        # Compute WT (Whole Tumor): labels {1, 2, 3}
        wt_pred = (pred > 0).float()
        wt_target = (target > 0).float()
        dice_wt = self.compute_dice(wt_pred, wt_target)

        # Compute TC (Tumor Core): labels {1, 3}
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
    """Functional interface for computing Dice coefficient."""
    metrics = DiceMetrics(smooth=smooth)
    return metrics.compute_dice(pred, target)


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sigmoid: bool = False,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """
    Compute Dice loss using MONAI's implementation.

    Args:
        pred: Predicted logits (B, C, H, W, D)
        target: Ground truth labels (B, H, W, D) or multi-channel (B, C, H, W, D)
        sigmoid: If True, use sigmoid activation, else softmax
        smooth: Smoothing factor

    Returns:
        Dice loss tensor
    """
    # Initialize MONAI DiceLoss
    # include_background=False is standard for multi-class dice loss
    # to avoid the background class dominating.
    # For BraTS sigmoid, we usually set include_background=True because 
    # all input channels are foreground regions (WT, TC, ET).
    
    # If softmax mode and target is (B, H, W, D), MONAI DiceLoss expects one-hot target
    # or it will try to do it itself but might fail if shapes don't align during broadcast
    if not sigmoid and target.dim() == pred.dim() - 1:
        num_classes = pred.shape[1]
        target = F.one_hot(target.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3).float()

    if sigmoid:
        # Multi-label / Sigmoid mode
        loss_func = MonaiDiceLoss(
            sigmoid=True,
            smooth_nr=smooth,
            smooth_dr=smooth,
            include_background=True, # In sigmoid mode, all 3 channels are foreground
            reduction="mean"
        )
    else:
        # Multi-class / Softmax mode
        loss_func = MonaiDiceLoss(
            softmax=True,
            smooth_nr=smooth,
            smooth_dr=smooth,
            include_background=False,
            reduction="mean"
        )
        
    return loss_func(pred, target)
