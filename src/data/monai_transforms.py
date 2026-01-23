"""MONAI-based transforms for BraTS 2023 dataset.

Provides dictionary-based transforms following MONAI best practices.
Designed for use with MONAI CacheDataset for optimized data loading.
"""

from __future__ import annotations

from typing import Any, Hashable, Mapping

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    Spacingd,
)


class ConvertToMultiChannelBasedOnBratsClassesd(MapTransform):
    """
    Convert BraTS segmentation labels to multi-channel format for sigmoid output.

    Target format (3 channels):
    - Channel 0: Whole Tumor (WT) = labels 1 + 2 + 3
    - Channel 1: Tumor Core (TC) = labels 1 + 3
    - Channel 2: Enhancing Tumor (ET) = label 3

    Note: Assumes labels have already been remapped from {0,1,2,4} to {0,1,2,3}.
    """

    def __call__(self, data: Mapping[Hashable, Any]) -> dict[Hashable, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            label = d[key]

            # Handle tensor or numpy
            if isinstance(label, torch.Tensor):
                # Remove channel dim if present (C, H, W, D) -> (H, W, D)
                if label.dim() == 4:
                    label = label.squeeze(0)

                result = []
                # WT: 1 | 2 | 3
                result.append((label == 1) | (label == 2) | (label == 3))
                # TC: 1 | 3
                result.append((label == 1) | (label == 3))
                # ET: 3
                result.append(label == 3)
                d[key] = torch.stack(result, dim=0).float()
            else:
                # Numpy array
                if label.ndim == 4:
                    label = label.squeeze(0)

                result = []
                result.append((label == 1) | (label == 2) | (label == 3))
                result.append((label == 1) | (label == 3))
                result.append(label == 3)
                d[key] = np.stack(result, axis=0).astype(np.float32)

        return d


class RemapBraTSLabelsd(MapTransform):
    """
    Remap BraTS labels from {0,1,2,4} to consecutive {0,1,2,3}.

    Original labels:
    - 0: Background
    - 1: NETC (Necrotic Tumor Core)
    - 2: SNFH (Peritumoral Edema)
    - 4: ET (Enhancing Tumor)

    Remapped to:
    - 0: Background
    - 1: NETC
    - 2: SNFH
    - 3: ET
    """

    def __call__(self, data: Mapping[Hashable, Any]) -> dict[Hashable, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            label = d[key]
            if isinstance(label, torch.Tensor):
                label = label.clone()
                label[label == 4] = 3
            else:
                label = label.copy()
                label[label == 4] = 3
            d[key] = label
        return d


class EnsureTyped(MapTransform):
    """
    Ensure tensor type for specified keys.

    Converts numpy arrays to PyTorch tensors.
    """

    def __init__(
        self,
        keys: KeysCollection,
        dtype: torch.dtype = torch.float32,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.dtype = dtype

    def __call__(self, data: Mapping[Hashable, Any]) -> dict[Hashable, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            val = d[key]
            if isinstance(val, np.ndarray):
                d[key] = torch.from_numpy(val).to(self.dtype)
            elif isinstance(val, torch.Tensor):
                d[key] = val.to(self.dtype)
        return d


def get_train_transforms(
    patch_size: tuple[int, int, int] = (128, 128, 128),
    pos_sample_ratio: float = 1.0,
    neg_sample_ratio: float = 1.0,
    num_samples: int = 1,
    use_multi_channel: bool = True,
) -> Compose:
    """
    Get training transforms following MONAI best practices.

    Args:
        patch_size: Size of random crop patches
        pos_sample_ratio: Ratio of positive (foreground) samples
        neg_sample_ratio: Ratio of negative (background) samples
        num_samples: Number of patches to extract per image
        use_multi_channel: If True, convert labels to multi-channel BraTS format

    Returns:
        Composed transform pipeline

    Note:
        When num_samples > 1, RandCropByPosNegLabeld returns a list of dicts.
        The DataLoader will handle batching these patches automatically.
    """
    transforms = [
        # Load NIfTI files
        LoadImaged(keys=["image", "label"]),
        # Ensure channel first: (H,W,D) -> (C,H,W,D)
        EnsureChannelFirstd(keys=["image", "label"]),
        # Remap labels 4 -> 3
        RemapBraTSLabelsd(keys=["label"]),
        # Standardize orientation
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        # Resample to isotropic spacing (optional, BraTS is usually 1mm)
        Spacingd(
            keys=["image", "label"],
            pixdim=(1.0, 1.0, 1.0),
            mode=("bilinear", "nearest"),
        ),
        # Intensity normalization (z-score, per channel, non-zero only)
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ]

    # Random crop centered on foreground
    # IMPORTANT: This must be after normalization but before multi-channel conversion
    transforms.append(
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=pos_sample_ratio,
            neg=neg_sample_ratio,
            num_samples=num_samples,
            image_key="image",
            image_threshold=0,
        )
    )

    # Data augmentation (applied to each cropped patch)
    transforms.extend([
        RandFlipd(keys=["image", "label"], spatial_axis=[0], prob=0.5),
        RandFlipd(keys=["image", "label"], spatial_axis=[1], prob=0.5),
        RandFlipd(keys=["image", "label"], spatial_axis=[2], prob=0.5),
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
        # Intensity augmentation
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
    ])

    # Add multi-channel conversion if using sigmoid output
    # IMPORTANT: This must be AFTER RandCropByPosNegLabeld
    if use_multi_channel:
        transforms.append(ConvertToMultiChannelBasedOnBratsClassesd(keys="label"))

    # Ensure tensor type
    transforms.append(EnsureTyped(keys=["image"], dtype=torch.float32))
    transforms.append(EnsureTyped(keys=["label"], dtype=torch.float32))

    return Compose(transforms)


def get_val_transforms(use_multi_channel: bool = True) -> Compose:
    """
    Get validation transforms.

    Validation uses full volume without random augmentation.

    Args:
        use_multi_channel: If True, convert labels to multi-channel BraTS format

    Returns:
        Composed transform pipeline
    """
    transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        RemapBraTSLabelsd(keys=["label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=(1.0, 1.0, 1.0),
            mode=("bilinear", "nearest"),
        ),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ]

    if use_multi_channel:
        transforms.append(ConvertToMultiChannelBasedOnBratsClassesd(keys="label"))

    transforms.append(EnsureTyped(keys=["image"], dtype=torch.float32))
    transforms.append(EnsureTyped(keys=["label"], dtype=torch.float32))

    return Compose(transforms)


def get_inference_transforms() -> Compose:
    """
    Get inference transforms (no labels needed).

    Returns:
        Composed transform pipeline for inference
    """
    return Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(
                keys=["image"],
                pixdim=(1.0, 1.0, 1.0),
                mode="bilinear",
            ),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            EnsureTyped(keys=["image"], dtype=torch.float32),
        ]
    )
