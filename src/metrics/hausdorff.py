"""
Hausdorff Distance (HD95) for 3D Brain Tumor Segmentation using MONAI

HD95 measures the 95th percentile of surface distances between
predicted and ground truth segmentation boundaries.

Uses MONAI's optimized implementation for consistent and efficient computation.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import torch
from monai.metrics.hausdorff_distance import HausdorffDistanceMetric


class HD95Metrics:
    """
    Computes HD95 for brain tumor segmentation (WT, TC, ET regions) using MONAI.

    For sigmoid/multi-label output:
    - Channel 0: WT (Whole Tumor)
    - Channel 1: TC (Tumor Core)
    - Channel 2: ET (Enhancing Tumor)

    For softmax/multi-class output:
    - Labels are converted to binary masks for each region
    """

    def __init__(self, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
        """
        Initialize HD95 metrics calculator.

        Args:
            spacing: Voxel spacing in mm (default 1mm isotropic for BraTS)
        """
        self.spacing = spacing
        # MONAI HausdorffDistanceMetric with 95th percentile
        self.hd95_metric = HausdorffDistanceMetric(
            include_background=False,
            percentile=95,
            directed=False,  # Symmetric HD95
            reduction="mean",
        )

    def compute_per_region_hd95(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, float]:
        """
        Compute HD95 for WT, TC, and ET regions.

        Args:
            pred: Predicted logits (B, 3, H, W, D) for sigmoid mode
                  or (B, C, H, W, D) for softmax mode
            target: Ground truth (B, 3, H, W, D) for sigmoid (multi-channel)
                    or (B, H, W, D) for softmax (integer labels)

        Returns:
            Dictionary with hd95_wt, hd95_tc, hd95_et, hd95_mean
        """
        # Case 1: Sigmoid / Multi-label mode
        # pred: (B, 3, H, W, D) logits, target: (B, 3, H, W, D) binary
        if target.dim() == 5 and target.shape[1] == 3:
            # Apply sigmoid and threshold
            pred_mask = (torch.sigmoid(pred) > 0.5).float()
            target_mask = target.float()

            # Compute HD95 for each channel (WT, TC, ET)
            hd95_values = self._compute_hd95_per_channel(pred_mask, target_mask)

            valid_values = [v for v in hd95_values if not np.isinf(v)]
            hd95_mean = float(np.mean(valid_values)) if valid_values else float("inf")

            return {
                "hd95_wt": hd95_values[0],
                "hd95_tc": hd95_values[1],
                "hd95_et": hd95_values[2],
                "hd95_mean": hd95_mean,
            }

        # Case 2: Softmax / Multi-class mode
        # pred: (B, C, H, W, D) logits, target: (B, H, W, D) integer labels
        if pred.dim() == 5:
            pred_classes = pred.argmax(dim=1)
        else:
            pred_classes = pred

        target_classes = target.long()

        # Convert to binary masks for each region
        # WT: all tumor (labels > 0)
        wt_pred = (pred_classes > 0).float().unsqueeze(1)
        wt_target = (target_classes > 0).float().unsqueeze(1)

        # TC: tumor core (labels 1, 3)
        tc_pred = ((pred_classes == 1) | (pred_classes == 3)).float().unsqueeze(1)
        tc_target = ((target_classes == 1) | (target_classes == 3)).float().unsqueeze(1)

        # ET: enhancing tumor (label 3)
        et_pred = (pred_classes == 3).float().unsqueeze(1)
        et_target = (target_classes == 3).float().unsqueeze(1)

        # Stack into multi-channel format: (B, 3, H, W, D)
        pred_mask = torch.cat([wt_pred, tc_pred, et_pred], dim=1)
        target_mask = torch.cat([wt_target, tc_target, et_target], dim=1)

        hd95_values = self._compute_hd95_per_channel(pred_mask, target_mask)

        valid_values = [v for v in hd95_values if not np.isinf(v)]
        hd95_mean = float(np.mean(valid_values)) if valid_values else float("inf")

        return {
            "hd95_wt": hd95_values[0],
            "hd95_tc": hd95_values[1],
            "hd95_et": hd95_values[2],
            "hd95_mean": hd95_mean,
        }

    def _compute_hd95_per_channel(
        self,
        pred_mask: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> list[float]:
        """
        Compute HD95 for each channel using MONAI.

        Args:
            pred_mask: (B, C, H, W, D) binary predictions
            target_mask: (B, C, H, W, D) binary targets

        Returns:
            List of HD95 values for each channel
        """
        batch_size, num_channels = pred_mask.shape[:2]
        hd95_per_channel: list[float] = []

        for c in range(num_channels):
            # Extract single channel: (B, 1, H, W, D)
            pred_c = pred_mask[:, c : c + 1, ...]
            target_c = target_mask[:, c : c + 1, ...]

            # Add background channel for MONAI (expects one-hot format)
            # MONAI with include_background=False will ignore channel 0
            pred_with_bg = torch.cat([1 - pred_c, pred_c], dim=1)
            target_with_bg = torch.cat([1 - target_c, target_c], dim=1)

            try:
                # Compute HD95 using MONAI
                hd95_result = self.hd95_metric(pred_with_bg, target_with_bg)

                if hd95_result is not None:
                    # Cast to tensor for type safety
                    hd95_tensor = cast(torch.Tensor, hd95_result)
                    if not torch.isnan(hd95_tensor).any():
                        hd95_per_channel.append(float(hd95_tensor.mean().item()))
                    else:
                        hd95_per_channel.append(float("inf"))
                else:
                    hd95_per_channel.append(float("inf"))
            except Exception:
                # Handle edge cases (empty masks, etc.)
                hd95_per_channel.append(float("inf"))

        return hd95_per_channel


def compute_hd95(
    pred: np.ndarray,
    target: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """
    Compute 95th percentile Hausdorff Distance using MONAI.

    Functional interface for single binary mask comparison.

    Args:
        pred: Binary prediction mask (H, W, D)
        target: Binary ground truth mask (H, W, D)
        spacing: Voxel spacing in mm (default 1mm isotropic)

    Returns:
        HD95 value in mm. Returns inf if either mask is empty.
    """
    # Convert to torch tensors with batch and channel dims: (1, 1, H, W, D)
    pred_tensor = torch.from_numpy(pred.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    target_tensor = torch.from_numpy(target.astype(np.float32)).unsqueeze(0).unsqueeze(0)

    # Add background channel
    pred_with_bg = torch.cat([1 - pred_tensor, pred_tensor], dim=1)
    target_with_bg = torch.cat([1 - target_tensor, target_tensor], dim=1)

    metric = HausdorffDistanceMetric(
        include_background=False,
        percentile=95,
        directed=False,
        reduction="mean",
    )

    try:
        result = metric(pred_with_bg, target_with_bg)
        if result is not None:
            result_tensor = cast(torch.Tensor, result)
            if not torch.isnan(result_tensor).any():
                return float(result_tensor.item())
    except Exception:
        pass

    return float("inf")
