"""On-the-fly data augmentation for brain tumor segmentation.

DEPRECATED: This module is not compatible with MONAI CacheDataset pipeline.
Use src/data/monai_transforms.py instead for MONAI-based augmentation.

Based on BraTS 2025 Task 1 winning solution (arXiv:2509.24973).
Implements dynamic augmentation during training without pre-generating data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from .transforms import ClassAdaptation, LabelScaling

if TYPE_CHECKING:
    from .dataset import BraTS2023Dataset


class MultiTumorInsertion:
    """Insert additional tumors from other samples via copy-paste.

    Phase 1: Copy-Paste method - copies tumor regions from donor samples.
    Phase 2: Will support GAN generation (interface pre-reserved).

    Args:
        dataset: Reference to dataset for accessing donor samples
        prob: Probability of applying insertion
        max_tumors: Maximum number of tumors to insert
        use_gan: Whether to use GAN generation (Phase 2, not implemented)
        gan_model_path: Path to GAN model (Phase 2, not implemented)
    """

    def __init__(
        self,
        dataset: BraTS2023Dataset | None = None,
        prob: float = 0.4,
        max_tumors: int = 2,
        use_gan: bool = False,
        gan_model_path: str | None = None,
    ) -> None:
        self.dataset = dataset
        self.prob = prob
        self.max_tumors = max_tumors
        self.use_gan = use_gan
        self.gan_model_path = gan_model_path

        if use_gan:
            raise NotImplementedError("GAN generation will be implemented in Phase 2")

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
        exclude_idx: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply multi-tumor insertion.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor
            exclude_idx: Index to exclude (current sample)

        Returns:
            Augmented image and label with additional tumors
        """
        if self.dataset is None:
            return image, label

        if np.random.random() >= self.prob:
            return image, label

        num_to_insert = np.random.randint(1, self.max_tumors + 1)

        for _ in range(num_to_insert):
            image, label = self._insert_copypaste_tumor(image, label, exclude_idx)

        return image, label

    def _insert_copypaste_tumor(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
        exclude_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy-paste a tumor from a random donor sample."""
        if self.dataset is None:
            return image, label

        dataset_len = len(self.dataset)
        if dataset_len < 2:
            return image, label

        donor_idx = np.random.randint(dataset_len)
        attempts = 0
        while donor_idx == exclude_idx and attempts < 10:
            donor_idx = np.random.randint(dataset_len)
            attempts += 1

        if donor_idx == exclude_idx:
            return image, label

        donor_image, donor_label = self.dataset.get_raw(donor_idx)

        tumor_mask = donor_label > 0
        if not tumor_mask.any():
            return image, label

        coords = torch.nonzero(tumor_mask, as_tuple=False)
        bbox_min = coords.min(dim=0).values
        bbox_max = coords.max(dim=0).values + 1

        tumor_size = bbox_max - bbox_min
        if (tumor_size < 4).any() or (tumor_size > 64).any():
            return image, label

        h_s, w_s, d_s = bbox_min.tolist()
        h_e, w_e, d_e = bbox_max.tolist()

        donor_tumor_label = donor_label[h_s:h_e, w_s:w_e, d_s:d_e].clone()
        donor_tumor_image = donor_image[:, h_s:h_e, w_s:w_e, d_s:d_e].clone()

        available_mask = (label == 0) & (image[0] > 0.1)
        if not available_mask.any():
            return image, label

        available_coords = torch.nonzero(available_mask, as_tuple=False)
        margin = max(tumor_size.max().item() // 2, 10)
        valid_indices = []

        for i in range(available_coords.shape[0]):
            coord = available_coords[i]
            if (
                coord[0] > margin
                and coord[0] < label.shape[0] - margin
                and coord[1] > margin
                and coord[1] < label.shape[1] - margin
                and coord[2] > margin
                and coord[2] < label.shape[2] - margin
            ):
                valid_indices.append(i)

        if not valid_indices:
            return image, label

        selected_idx = valid_indices[np.random.randint(len(valid_indices))]
        insert_center = available_coords[selected_idx]

        half_size = tumor_size // 2
        insert_start = insert_center - half_size
        insert_end = insert_start + tumor_size

        img_shape = torch.tensor(label.shape)
        insert_start = torch.clamp(insert_start, min=0)
        insert_end = torch.clamp(insert_end, max=img_shape)

        actual_size = insert_end - insert_start
        if (actual_size < tumor_size).any():
            crop_size = actual_size
            donor_tumor_label = donor_tumor_label[: crop_size[0], : crop_size[1], : crop_size[2]]
            donor_tumor_image = donor_tumor_image[:, : crop_size[0], : crop_size[1], : crop_size[2]]

        is_h, is_w, is_d = insert_start.tolist()
        ie_h, ie_w, ie_d = insert_end.tolist()

        out_image = image.clone()
        out_label = label.clone()

        tumor_region_mask = donor_tumor_label > 0
        blurred_mask = self._create_blending_mask(tumor_region_mask)

        for c in range(image.shape[0]):
            target_region = out_image[c, is_h:ie_h, is_w:ie_w, is_d:ie_d]
            source_region = donor_tumor_image[c]
            blended = target_region * (1 - blurred_mask) + source_region * blurred_mask
            out_image[c, is_h:ie_h, is_w:ie_w, is_d:ie_d] = blended

        label_region = out_label[is_h:ie_h, is_w:ie_w, is_d:ie_d]
        label_region[tumor_region_mask] = donor_tumor_label[tumor_region_mask]

        return out_image, out_label

    def _create_blending_mask(self, tumor_mask: torch.Tensor) -> torch.Tensor:
        """Create a smooth blending mask for seamless tumor insertion."""
        mask_np = tumor_mask.float().numpy()
        blurred = gaussian_filter(mask_np.astype(float), sigma=2.0)
        blurred = np.clip(blurred, 0, 1)
        return torch.from_numpy(blurred).float()

    def __repr__(self) -> str:
        return f"MultiTumorInsertion(prob={self.prob}, max_tumors={self.max_tumors})"


class OnTheFlyAugmentor:
    """Container for on-the-fly augmentation transforms.

    Combines LabelScaling, ClassAdaptation, and MultiTumorInsertion
    into a single augmentation pipeline applied during training.

    Args:
        dataset: Reference to dataset (needed for MultiTumorInsertion)
        label_scaling: Enable LabelScaling transform
        class_adaptation: Enable ClassAdaptation transform
        multi_tumor: Enable MultiTumorInsertion transform
        label_scaling_range: Scale range for LabelScaling
        class_adapt_prob: Probability for ClassAdaptation
        multi_tumor_prob: Probability for MultiTumorInsertion
        max_tumors: Maximum tumors for MultiTumorInsertion
        use_gan_generator: Use GAN for tumor generation (Phase 2)
        gan_model_path: Path to GAN model (Phase 2)
    """

    def __init__(
        self,
        dataset: BraTS2023Dataset | None = None,
        label_scaling: bool = True,
        class_adaptation: bool = True,
        multi_tumor: bool = True,
        label_scaling_range: tuple[float, float] = (0.1, 0.8),
        class_adapt_prob: float = 0.7,
        multi_tumor_prob: float = 0.4,
        max_tumors: int = 2,
        use_gan_generator: bool = False,
        gan_model_path: str | None = None,
    ) -> None:
        self.dataset = dataset

        self._label_scaling = (
            LabelScaling(scale_range=label_scaling_range) if label_scaling else None
        )

        self._class_adaptation = (
            ClassAdaptation(prob=class_adapt_prob) if class_adaptation else None
        )

        self._multi_tumor = (
            MultiTumorInsertion(
                dataset=dataset,
                prob=multi_tumor_prob,
                max_tumors=max_tumors,
                use_gan=use_gan_generator,
                gan_model_path=gan_model_path,
            )
            if multi_tumor
            else None
        )

    def set_dataset(self, dataset: BraTS2023Dataset) -> None:
        """Set dataset reference (for deferred initialization)."""
        self.dataset = dataset
        if self._multi_tumor is not None:
            self._multi_tumor.dataset = dataset

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
        idx: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply on-the-fly augmentation pipeline.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor
            idx: Current sample index (excluded from donor pool)

        Returns:
            Augmented image and label
        """
        if self._label_scaling is not None:
            image, label = self._label_scaling(image, label)

        if self._class_adaptation is not None:
            image, label = self._class_adaptation(image, label)

        if self._multi_tumor is not None:
            image, label = self._multi_tumor(image, label, exclude_idx=idx)

        return image, label

    def __repr__(self) -> str:
        components = []
        if self._label_scaling:
            components.append(repr(self._label_scaling))
        if self._class_adaptation:
            components.append(repr(self._class_adaptation))
        if self._multi_tumor:
            components.append(repr(self._multi_tumor))
        return f"OnTheFlyAugmentor([{', '.join(components)}])"
