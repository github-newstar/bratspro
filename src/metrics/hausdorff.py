"""
Hausdorff Distance (HD95) for 3D Brain Tumor Segmentation

HD95 measures the 95th percentile of surface distances between
predicted and ground truth segmentation boundaries.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy import ndimage


def _get_surface_points(mask: np.ndarray) -> np.ndarray:
    """Extract surface voxel coordinates using morphological erosion."""
    if mask.sum() == 0:
        return np.array([]).reshape(0, 3)

    struct = ndimage.generate_binary_structure(3, 1)
    eroded = ndimage.binary_erosion(mask, struct)
    surface = mask & ~eroded

    return np.array(np.where(surface)).T


def _compute_surface_distances(
    pred_points: np.ndarray,
    target_points: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Compute distances from pred surface to nearest target surface point."""
    if pred_points.shape[0] == 0 or target_points.shape[0] == 0:
        return np.array([])

    # Apply voxel spacing
    pred_scaled = pred_points * np.array(spacing)
    target_scaled = target_points * np.array(spacing)

    # Use KD-tree for efficient nearest neighbor search
    from scipy.spatial import cKDTree

    tree = cKDTree(target_scaled)
    distances, _ = tree.query(pred_scaled)

    return distances


def compute_hd95(
    pred: np.ndarray,
    target: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """
    Compute 95th percentile Hausdorff Distance.

    Args:
        pred: Binary prediction mask (H, W, D)
        target: Binary ground truth mask (H, W, D)
        spacing: Voxel spacing in mm (default 1mm isotropic)

    Returns:
        HD95 value in mm. Returns inf if either mask is empty.
    """
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return float("inf")

    pred_surface = _get_surface_points(pred)
    target_surface = _get_surface_points(target)

    if pred_surface.shape[0] == 0 or target_surface.shape[0] == 0:
        return float("inf")

    # Symmetric: pred->target and target->pred
    dist_pred_to_target = _compute_surface_distances(pred_surface, target_surface, spacing)
    dist_target_to_pred = _compute_surface_distances(target_surface, pred_surface, spacing)

    all_distances = np.concatenate([dist_pred_to_target, dist_target_to_pred])

    return float(np.percentile(all_distances, 95))


class HD95Metrics:
    """Computes HD95 for brain tumor segmentation (WT, TC, ET regions)."""

    def __init__(self, spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
        self.spacing = spacing

    def compute_per_region_hd95(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute HD95 for WT, TC, and ET regions.

        Args:
            pred: Predicted segmentation (B, C, H, W, D) logits or (B, H, W, D) classes
            target: Ground truth (B, H, W, D), values 0-3

        Returns:
            Dictionary with hd95_wt, hd95_tc, hd95_et, hd95_mean
        """
        if pred.dim() == 5:
            pred = pred.argmax(dim=1)

        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()

        hd95_wt_list, hd95_tc_list, hd95_et_list = [], [], []

        batch_size = pred_np.shape[0]
        for b in range(batch_size):
            p, t = pred_np[b], target_np[b]

            # WT: all tumor (labels > 0)
            wt_pred, wt_target = p > 0, t > 0
            hd95_wt = compute_hd95(wt_pred, wt_target, self.spacing)
            if not np.isinf(hd95_wt):
                hd95_wt_list.append(hd95_wt)

            # TC: tumor core (labels 1, 3)
            tc_pred = (p == 1) | (p == 3)
            tc_target = (t == 1) | (t == 3)
            hd95_tc = compute_hd95(tc_pred, tc_target, self.spacing)
            if not np.isinf(hd95_tc):
                hd95_tc_list.append(hd95_tc)

            # ET: enhancing tumor (label 3)
            et_pred, et_target = p == 3, t == 3
            hd95_et = compute_hd95(et_pred, et_target, self.spacing)
            if not np.isinf(hd95_et):
                hd95_et_list.append(hd95_et)

        hd95_wt = np.mean(hd95_wt_list) if hd95_wt_list else float("inf")
        hd95_tc = np.mean(hd95_tc_list) if hd95_tc_list else float("inf")
        hd95_et = np.mean(hd95_et_list) if hd95_et_list else float("inf")

        valid = [v for v in [hd95_wt, hd95_tc, hd95_et] if not np.isinf(v)]
        hd95_mean = np.mean(valid) if valid else float("inf")

        return {
            "hd95_wt": float(hd95_wt),
            "hd95_tc": float(hd95_tc),
            "hd95_et": float(hd95_et),
            "hd95_mean": float(hd95_mean),
        }
