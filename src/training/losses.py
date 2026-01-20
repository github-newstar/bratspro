"""Loss functions for 3D brain tumor segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """
    Compute Dice loss for multi-class segmentation.

    Args:
        pred: Predicted logits (B, C, H, W, D)
        target: Ground truth labels (B, H, W, D)
        smooth: Smoothing factor

    Returns:
        Dice loss scalar tensor
    """
    # Apply softmax to get probabilities
    pred_softmax = F.softmax(pred, dim=1)

    batch_size = pred.shape[0]
    num_classes = pred.shape[1]
    dice_sum = 0.0

    # Compute Dice for each foreground class (excluding background)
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

    # Average Dice over all foreground classes
    num_foreground_classes = num_classes - 1
    mean_dice = dice_sum / num_foreground_classes

    # Dice loss
    loss = 1.0 - mean_dice
    return loss


def ce_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute cross-entropy loss for multi-class segmentation.

    Args:
        pred: Predicted logits (B, C, H, W, D)
        target: Ground truth labels (B, H, W, D)
        class_weights: Optional weights for each class

    Returns:
        CE loss scalar tensor
    """
    # PyTorch's cross_entropy expects (N, C) for input and (N,) for target
    # Reshape pred from (B, C, H, W, D) to (B*H*W*D, C)
    # Reshape target from (B, H, W, D) to (B*H*W*D,)
    pred_flat = pred.permute(0, 2, 3, 4, 1).contiguous().view(-1, pred.shape[1])
    target_flat = target.view(-1)

    # Compute cross-entropy loss
    loss = F.cross_entropy(pred_flat, target_flat, weight=class_weights)

    return loss


def combined_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    dice_weight: float = 1.0,
    ce_weight: float = 0.5,
) -> torch.Tensor:
    """
    Combined Dice and cross-entropy loss.

    Args:
        pred: Predicted logits (B, C, H, W, D)
        target: Ground truth labels (B, H, W, D)
        dice_weight: Weight for Dice loss component
        ce_weight: Weight for CE loss component

    Returns:
        Combined loss scalar tensor
    """
    d_loss = dice_loss(pred, target)
    c_loss = ce_loss(pred, target)

    return dice_weight * d_loss + ce_weight * c_loss
