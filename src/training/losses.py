"""Loss functions for 3D brain tumor segmentation using MONAI."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from monai.losses.dice import DiceCELoss, DiceLoss


def get_dice_ce_loss(
    sigmoid: bool = True,
    softmax: bool = False,
    include_background: bool = False,
    lambda_dice: float = 1.0,
    lambda_ce: float = 1.0,
) -> DiceCELoss:
    """
    Get MONAI DiceCELoss configured for BraTS segmentation.

    Args:
        sigmoid: Use sigmoid activation (multi-label BraTS format)
        softmax: Use softmax activation (mutually exclusive classes)
        include_background: Include background class in loss
        lambda_dice: Weight for Dice component
        lambda_ce: Weight for CE component

    Returns:
        Configured DiceCELoss instance
    """
    return DiceCELoss(
        include_background=include_background,
        to_onehot_y=False,
        sigmoid=sigmoid,
        softmax=softmax,
        squared_pred=True,
        lambda_dice=lambda_dice,
        lambda_ce=lambda_ce,
        smooth_nr=0,
        smooth_dr=1e-5,
    )


def get_dice_loss(sigmoid: bool = True, include_background: bool = False) -> DiceLoss:
    """
    Get MONAI DiceLoss configured for BraTS segmentation.

    Args:
        sigmoid: Use sigmoid activation (multi-label BraTS format)
        include_background: Include background class in loss

    Returns:
        Configured DiceLoss instance
    """
    return DiceLoss(
        include_background=include_background,
        to_onehot_y=False,
        sigmoid=sigmoid,
        squared_pred=True,
        smooth_nr=0,
        smooth_dr=1e-5,
    )


# Legacy functions for backward compatibility


def dice_loss_legacy(
    pred: torch.Tensor,
    target: torch.Tensor,
    sigmoid: bool = False,
    smooth: float = 1e-5,
    start_idx: int = 1,
) -> torch.Tensor:
    """Legacy dice loss - use get_dice_loss() instead."""
    if sigmoid:
        pred_act = torch.sigmoid(pred)
        intersection = (pred_act * target).sum(dim=(2, 3, 4))
        union = pred_act.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
        dice_score = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice_score.mean()

    pred_softmax = F.softmax(pred, dim=1)
    batch_size = pred.shape[0]
    num_classes = pred.shape[1]
    dice_sum = 0.0

    for class_idx in range(start_idx, num_classes):
        pred_class = pred_softmax[:, class_idx, ...].contiguous().view(batch_size, -1)
        target_class = (target == class_idx).float().view(batch_size, -1)
        intersection = (pred_class * target_class).sum(dim=1)
        union = pred_class.sum(dim=1) + target_class.sum(dim=1)
        dice_class = (2.0 * intersection + smooth) / (union + smooth)
        dice_sum += dice_class.mean()

    num_foreground_classes = num_classes - start_idx
    mean_dice = dice_sum / max(num_foreground_classes, 1)
    return torch.tensor(1.0) - mean_dice


def ce_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Legacy CE loss - use get_dice_ce_loss() instead."""
    pred_flat = pred.permute(0, 2, 3, 4, 1).contiguous().view(-1, pred.shape[1])
    target_flat = target.view(-1)
    return F.cross_entropy(pred_flat, target_flat, weight=class_weights)


def combined_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    dice_weight: float = 1.0,
    ce_weight: float = 1.0,
    sigmoid: bool = False,
) -> torch.Tensor:
    """Legacy combined loss - use get_dice_ce_loss() instead."""
    d_loss = dice_loss_legacy(pred, target, sigmoid=sigmoid)

    if sigmoid:
        c_loss = F.binary_cross_entropy_with_logits(pred, target.float())
    else:
        c_loss = ce_loss(pred, target)

    return dice_weight * d_loss + ce_weight * c_loss
