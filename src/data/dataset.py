"""
BraTS Dataset Loading and Preprocessing for 3D Brain Tumor Segmentation

Supports BraTS 2023 GLI Challenge dataset format with 4-modal MRI images.

This module provides two approaches for data loading:
1. Legacy BraTS2023Dataset - Custom dataset with manual loading
2. MONAI-compatible functions - For use with CacheDataset (recommended)

MONAI Usage Example:
    from monai.data import CacheDataset
    from src.data.dataset import get_brats_file_list
    from src.data.monai_transforms import get_train_transforms

    train_files = get_brats_file_list(root_dir, split="train")
    train_ds = CacheDataset(
        data=train_files,
        transform=get_train_transforms(),
        cache_rate=1.0,
    )
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

if TYPE_CHECKING:
    from .onthefly_augmentation import OnTheFlyAugmentor


class SampleDict(TypedDict):
    """Legacy sample dict format."""

    patient_id: str
    modalities: dict[str, str]
    seg: str


class MONAIFileDict(TypedDict):
    """MONAI-compatible file dictionary: image paths list + label path."""

    image: list[str]
    label: str
    patient_id: str


MODALITIES = ["t1n", "t1c", "t2w", "t2f"]


def get_brats_file_list(
    root_dir: str | Path,
    split: str = "train",
    train_ratio: float = 0.8,
    seed: int = 42,
) -> list[MONAIFileDict]:
    """
    Get list of BraTS file dictionaries for MONAI CacheDataset.

    This function returns data in MONAI's expected format:
    - image: list of file paths for all modalities
    - label: segmentation file path

    Args:
        root_dir: Root directory containing BraTS data
        split: 'train' or 'val'
        train_ratio: Ratio of data for training (default 0.8)
        seed: Random seed for reproducible splitting

    Returns:
        List of dictionaries with 'image', 'label', and 'patient_id' keys

    Example:
        >>> files = get_brats_file_list("/data/BraTS2023", split="train")
        >>> files[0]
        {
            'image': ['/data/.../t1n.nii.gz', '/data/.../t1c.nii.gz', ...],
            'label': '/data/.../seg.nii.gz',
            'patient_id': 'BraTS-GLI-00001-000'
        }
    """
    root_dir = Path(root_dir)
    all_samples = _find_all_samples(root_dir)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(all_samples))
    split_idx = int(len(indices) * train_ratio)

    if split == "train":
        selected_indices = indices[:split_idx]
    else:
        selected_indices = indices[split_idx:]

    file_list = []
    for idx in selected_indices:
        sample = all_samples[idx]
        image_paths = [sample["modalities"][mod] for mod in MODALITIES]
        file_list.append(
            {
                "image": image_paths,
                "label": sample["seg"],
                "patient_id": sample["patient_id"],
            }
        )

    print(f"Found {len(file_list)} samples for {split} split")
    return file_list


def _find_all_samples(root_dir: Path) -> list[SampleDict]:
    """
    Find all valid samples in the dataset directory.

    Args:
        root_dir: Root directory containing patient folders

    Returns:
        List of sample dictionaries containing modality paths
    """
    samples = []

    for patient_dir in sorted(root_dir.iterdir()):
        if not patient_dir.is_dir():
            continue

        patient_id = patient_dir.name
        modality_files = {}
        seg_file = None

        for modality in MODALITIES:
            pattern = f"{patient_id}-{modality}.nii.gz"
            modality_path = patient_dir / pattern

            if modality_path.exists():
                modality_files[modality] = str(modality_path)
            else:
                alt_pattern = f"{patient_id}_{modality}.nii.gz"
                alt_path = patient_dir / alt_pattern
                if alt_path.exists():
                    modality_files[modality] = str(alt_path)

        seg_patterns = [
            f"{patient_id}-seg.nii.gz",
            f"{patient_id}_seg.nii.gz",
        ]

        for seg_pattern in seg_patterns:
            seg_path = patient_dir / seg_pattern
            if seg_path.exists():
                seg_file = str(seg_path)
                break

        if len(modality_files) == 4 and seg_file is not None:
            samples.append(
                {
                    "patient_id": patient_id,
                    "modalities": modality_files,
                    "seg": seg_file,
                }
            )

    return samples


class BraTS2023Dataset(Dataset):
    """
    BraTS 2023 GLI Challenge dataset loader.

    Expected directory structure:
    data/BraTS2023/
    └── BraTS-GLI-xxxxx-xxxx/
        ├── BraTS-GLI-xxxxx-xxxx-t1n.nii.gz
        ├── BraTS-GLI-xxxxx-xxxx-t1c.nii.gz
        ├── BraTS-GLI-xxxxx-xxxx-t2w.nii.gz
        ├── BraTS-GLI-xxxxx-xxxx-t2f.nii.gz
        └── BraTS-GLI-xxxxx-xxxx-seg.nii.gz

    Modalities:
    - t1n: T1 native
    - t1c: T1 contrast-enhanced
    - t2w: T2 weighted
    - t2f: T2 FLAIR
    - seg: Segmentation labels (0=bg, 1=WT, 2=TC, 4=ET)

    Labels are remapped to be consecutive: 0=bg, 1=WT, 2=TC, 3=ET
    """

    # Modality file patterns
    MODALITIES = ["t1n", "t1c", "t2w", "t2f"]

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform: Callable | None = None,
        patch_size: int = 128,
        center_crop: int | None = None,
        onthefly_augmentor: OnTheFlyAugmentor | None = None,
        training: bool = True,
    ) -> None:
        """
        Initialize BraTS2023 dataset.

        Args:
            root_dir: Root directory containing BraTS data (e.g., data/BraTS2023/)
            split: Data split ('train' or 'val')
            transform: Optional transform to apply to samples
            patch_size: Size of 3D patch to extract (default: 128)
            center_crop: If set, center crop to this size before patch extraction
            onthefly_augmentor: On-the-fly augmentor for tumor manipulation (Phase 1)
            training: Whether in training mode (augmentor only applied if True)
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.patch_size = patch_size
        self.center_crop = center_crop
        self.onthefly_augmentor = onthefly_augmentor
        self.training = training

        # Find all patient directories
        self.samples = self._find_samples()
        print(f"Found {len(self.samples)} samples in {root_dir}")

        # Set dataset reference in augmentor for MultiTumorInsertion
        if self.onthefly_augmentor is not None:
            self.onthefly_augmentor.set_dataset(self)

    def _find_samples(self) -> list[SampleDict]:
        """
        Find all valid samples in the dataset directory.

        Returns:
            List of sample dictionaries containing modality paths
        """
        samples = []

        # Walk through all patient directories
        for patient_dir in sorted(self.root_dir.iterdir()):
            if not patient_dir.is_dir():
                continue

            patient_id = patient_dir.name

            # Check if all modalities exist
            modality_files = {}
            seg_file = None

            for modality in self.MODALITIES:
                pattern = f"{patient_id}-{modality}.nii.gz"
                modality_path = patient_dir / pattern

                if modality_path.exists():
                    modality_files[modality] = str(modality_path)
                else:
                    # Try alternative naming convention
                    alt_pattern = f"{patient_id}_{modality}.nii.gz"
                    alt_path = patient_dir / alt_pattern
                    if alt_path.exists():
                        modality_files[modality] = str(alt_path)

            # Find segmentation file
            seg_patterns = [
                f"{patient_id}-seg.nii.gz",
                f"{patient_id}_seg.nii.gz",
            ]

            for seg_pattern in seg_patterns:
                seg_path = patient_dir / seg_pattern
                if seg_path.exists():
                    seg_file = str(seg_path)
                    break

            # Only include if all modalities and segmentation exist
            if len(modality_files) == 4 and seg_file is not None:
                samples.append(
                    {
                        "patient_id": patient_id,
                        "modalities": modality_files,
                        "seg": seg_file,
                    }
                )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def get_raw(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Load raw image and label without transforms (for MultiTumorInsertion donor sampling).

        Returns normalized image and remapped label, but does NOT apply:
        - center_crop
        - patch extraction
        - transforms
        - on-the-fly augmentation
        """
        sample = self.samples[idx]

        images = []
        for modality in self.MODALITIES:
            img_path = sample["modalities"][modality]
            img_nii = nib.load(img_path)
            img_data = img_nii.get_fdata()
            images.append(img_data)

        image = np.stack(images, axis=-1)
        image = np.transpose(image, (3, 0, 1, 2)).astype(np.float32)
        image = self._normalize_zscore(image)

        seg_nii = nib.load(sample["seg"])
        seg_data = seg_nii.get_fdata()
        seg_data[seg_data == 4] = 3

        image = torch.from_numpy(image).float()
        label = torch.from_numpy(seg_data).long()

        return image, label

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """
        Load and return a single sample.

        Args:
            idx: Sample index

        Returns:
            Dictionary with:
                - image: (4, H, W, D) tensor of 4 modalities
                - label: (H, W, D) tensor of segmentation labels
                - patient_id: Patient identifier string
        """
        sample = self.samples[idx]

        # Load all 4 modalities
        images = []
        for modality in self.MODALITIES:
            img_path = sample["modalities"][modality]
            img_nii = nib.load(img_path)
            img_data = img_nii.get_fdata()
            images.append(img_data)

        # Stack modalities: (H, W, D, 4) -> (4, H, W, D)
        image = np.stack(images, axis=-1)
        image = np.transpose(image, (3, 0, 1, 2)).astype(np.float32)

        # Z-score normalization (per-channel, non-zero region only)
        image = self._normalize_zscore(image)

        # Load segmentation
        seg_nii = nib.load(sample["seg"])
        seg_data = seg_nii.get_fdata()

        # Remap labels: {0, 1, 2, 4} -> {0, 1, 2, 3}
        # Label 4 (ET) becomes 3
        seg_data[seg_data == 4] = 3

        label = torch.from_numpy(seg_data).long()

        # Convert to tensor
        image = torch.from_numpy(image).float()

        # Apply on-the-fly augmentation (before crop/patch/transforms)
        if self.onthefly_augmentor is not None and self.training:
            image, label = self.onthefly_augmentor(image, label, idx=idx)

        # Apply center crop if specified
        if self.center_crop is not None:
            image, label = self._center_crop(image, label, self.center_crop)

        # Extract random patch
        image, label = self._extract_patch(image, label)

        # Apply transforms
        if self.transform is not None:
            image, label = self.transform(image, label)

        return {
            "image": image,  # (4, patch_size, patch_size, patch_size)
            "label": label,  # (patch_size, patch_size, patch_size)
            "patient_id": sample["patient_id"],
        }

    def _normalize_zscore(self, image: np.ndarray) -> np.ndarray:
        """Z-score normalize each channel using only non-zero voxels (brain tissue)."""
        for c in range(image.shape[0]):
            channel = image[c]
            mask = channel > 0
            if mask.sum() > 0:
                mean = channel[mask].mean()
                std = channel[mask].std()
                image[c] = np.where(mask, (channel - mean) / max(std, 1e-8), 0)
        return image

    def _center_crop(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
        crop_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Center crop to specified size.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor
            crop_size: Size to crop to

        Returns:
            Cropped image and label
        """
        _, h, w, d = image.shape

        # Calculate crop boundaries
        h_start = max(0, (h - crop_size) // 2)
        h_end = h_start + crop_size
        w_start = max(0, (w - crop_size) // 2)
        w_end = w_start + crop_size
        d_start = max(0, (d - crop_size) // 2)
        d_end = d_start + crop_size

        # Adjust if image is smaller than crop_size
        if h_end > h:
            h_start = 0
            h_end = h
        if w_end > w:
            w_start = 0
            w_end = w
        if d_end > d:
            d_start = 0
            d_end = d

        image = image[:, h_start:h_end, w_start:w_end, d_start:d_end]
        label = label[h_start:h_end, w_start:w_end, d_start:d_end]

        # Pad if necessary
        if image.shape[1:] != (crop_size, crop_size, crop_size):
            pad_size = crop_size
            padding = [
                (0, pad_size - image.shape[3]),  # D
                (0, pad_size - image.shape[2]),  # W
                (0, pad_size - image.shape[1]),  # H
                (0, 0),  # Channels
            ]
            image = torch.nn.functional.pad(image, padding)
            label = torch.nn.functional.pad(label, padding[:3])

        return image, label

    def _extract_patch(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract random patch centered on tumor region if possible.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor

        Returns:
            Patch of size (patch_size, patch_size, patch_size)
        """
        _, h, w, d = image.shape
        patch_size = self.patch_size

        # Find tumor region (any non-zero label)
        tumor_mask = label > 0
        if tumor_mask.any():
            # Get coordinates of tumor voxels
            tumor_coords = torch.nonzero(tumor_mask, as_tuple=False)

            # Randomly select a tumor voxel as center
            idx = torch.randint(0, tumor_coords.shape[0], (1,)).item()
            center = tumor_coords[idx]  # (h, w, d)
        else:
            # No tumor found, use center of image
            center = torch.tensor([h // 2, w // 2, d // 2])

        # Calculate patch boundaries
        half_size = patch_size // 2
        h_start = max(0, center[0].item() - half_size)
        h_end = min(h, h_start + patch_size)
        h_start = max(0, h_end - patch_size)  # Adjust if near boundary

        w_start = max(0, center[1].item() - half_size)
        w_end = min(w, w_start + patch_size)
        w_start = max(0, w_end - patch_size)

        d_start = max(0, center[2].item() - half_size)
        d_end = min(d, d_start + patch_size)
        d_start = max(0, d_end - patch_size)

        # Extract patch
        image_patch = image[:, h_start:h_end, w_start:w_end, d_start:d_end]
        label_patch = label[h_start:h_end, w_start:w_end, d_start:d_end]

        # Pad if patch is smaller than patch_size
        if image_patch.shape[1:] != (patch_size, patch_size, patch_size):
            pad_size = patch_size
            padding = [
                (0, pad_size - image_patch.shape[3]),
                (0, pad_size - image_patch.shape[2]),
                (0, pad_size - image_patch.shape[1]),
                (0, 0),
            ]
            image_patch = torch.nn.functional.pad(image_patch, padding)
            label_patch = torch.nn.functional.pad(label_patch, padding[:3])

        return image_patch, label_patch


def get_dataloader(
    root_dir: str,
    batch_size: int = 2,
    num_workers: int = 0,
    patch_size: int = 128,
    split: str = "train",
    **kwargs,
) -> DataLoader:
    """
    Create a DataLoader for BraTS dataset.

    Args:
        root_dir: Root directory of BraTS dataset
        batch_size: Number of samples per batch
        num_workers: Number of worker processes (use 0 on Mac)
        patch_size: Size of 3D patches
        split: 'train' or 'val'
        **kwargs: Additional arguments passed to BraTS2023Dataset

    Returns:
        DataLoader instance
    """
    dataset = BraTS2023Dataset(
        root_dir=root_dir,
        split=split,
        patch_size=patch_size,
        **kwargs,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=(num_workers > 0),  # Only pin memory if using workers
    )
