"""
Data augmentation transforms for 3D brain tumor segmentation.

Implements geometric augmentations: flipping, rotation, elastic deformation,
and segmentation-aware label-mask transform.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates


class RandomFlip:
    """
    Apply random spatial flipping along H, W, D axes.

    Flipping is applied independently to each axis with probability 0.5.
    """

    def __init__(self, p: float = 0.5) -> None:
        """
        Initialize random flip transform.

        Args:
            p: Probability of flipping each axis (default: 0.5)
        """
        self.p = p

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply random flip to image and label.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor

        Returns:
            Flipped image and label
        """
        # Flip along H axis (height)
        if torch.rand(1).item() < self.p:
            image = torch.flip(image, dims=[1])
            label = torch.flip(label, dims=[0])

        # Flip along W axis (width)
        if torch.rand(1).item() < self.p:
            image = torch.flip(image, dims=[2])
            label = torch.flip(label, dims=[1])

        # Flip along D axis (depth)
        if torch.rand(1).item() < self.p:
            image = torch.flip(image, dims=[3])
            label = torch.flip(label, dims=[2])

        return image, label


class RandomRotation:
    """
    Apply random 90-degree rotations in the H-W plane.

    Only rotates in the axial plane (H-W) to maintain slice consistency.
    """

    def __init__(self, p: float = 0.5) -> None:
        """
        Initialize random rotation transform.

        Args:
            p: Probability of applying rotation (default: 0.5)
        """
        self.p = p

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply random rotation to image and label.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor

        Returns:
            Rotated image and label
        """
        if torch.rand(1).item() >= self.p:
            return image, label

        k = int(torch.randint(0, 4, (1,)).item())

        image = torch.rot90(image, k, dims=[1, 2])
        label = torch.rot90(label, k, dims=[0, 1])

        return image, label


class RandomElastic:
    """
    Apply random 3D elastic deformation for data augmentation.

    Uses scipy's gaussian_filter to generate smooth displacement fields
    and map_coordinates for interpolation.
    """

    def __init__(
        self,
        p: float = 0.3,
        alpha: float = 500,
        sigma: float = 20,
    ) -> None:
        """
        Initialize random elastic deformation.

        Args:
            p: Probability of applying deformation (default: 0.3)
            alpha: Deformation strength (default: 500)
            sigma: Smoothness of deformation (default: 20)
        """
        self.p = p
        self.alpha = alpha
        self.sigma = sigma

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply random elastic deformation to image and label.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor

        Returns:
            Deformed image and label
        """
        if torch.rand(1).item() >= self.p:
            return image, label

        # Convert to numpy for scipy operations
        image_np = image.numpy()
        label_np = label.numpy()

        # Get spatial shape
        _, h, w, d = image_np.shape
        shape = (h, w, d)

        # Generate random displacement field
        dx = self._generate_displacement(shape)
        dy = self._generate_displacement(shape)
        dz = self._generate_displacement(shape)

        # Create coordinate grid
        coordinates = self._create_coordinates(shape)

        # Apply displacement
        new_coordinates = (
            coordinates[0] + dx,
            coordinates[1] + dy,
            coordinates[2] + dz,
        )

        # Apply deformation to each channel
        deformed_image = np.zeros_like(image_np)
        for c in range(image_np.shape[0]):
            deformed_image[c] = map_coordinates(
                image_np[c],
                new_coordinates,
                order=1,  # Linear interpolation for images
                mode="constant",
                prefilter=False,
            )

        # Apply deformation to label (nearest neighbor)
        deformed_label = map_coordinates(
            label_np,
            new_coordinates,
            order=0,  # Nearest neighbor for labels
            mode="constant",
            prefilter=False,
        )

        # Convert back to torch
        deformed_image = torch.from_numpy(deformed_image).float()
        deformed_label = torch.from_numpy(deformed_label).long()

        return deformed_image, deformed_label

    def _generate_displacement(self, shape: tuple[int, int, int]) -> np.ndarray:
        """Generate smoothed random displacement field."""
        random_field = np.random.randn(*shape)
        smoothed = gaussian_filter(random_field, self.sigma)
        return smoothed * self.alpha / 10.0  # Scale down for reasonable deformation

    def _create_coordinates(self, shape: tuple[int, int, int]) -> tuple[np.ndarray, ...]:
        """Create coordinate grid for the given shape."""
        h, w, d = shape
        z, y, x = np.meshgrid(
            np.arange(d),
            np.arange(h),
            np.arange(w),
            indexing="ij",
        )
        return (z, y, x)

    def __repr__(self) -> str:
        return f"RandomElastic(p={self.p}, alpha={self.alpha}, sigma={self.sigma})"


class LabelMaskElastic:
    """
    Segmentation-aware elastic deformation that applies aggressive deformation
    to tumor regions while preserving normal brain tissue structure.

    This is the core innovation from the BraTS-SSA 2025 winning solution:
    - Tumor regions receive aggressive elastic deformation (alpha=2000)
    - Normal brain tissue receives mild deformation (alpha=500)
    - Preserves anatomical plausibility while increasing tumor boundary diversity
    """

    def __init__(
        self,
        tumor_alpha: float = 2000,
        brain_alpha: float = 500,
        tumor_sigma: float = 15,
        brain_sigma: float = 25,
    ) -> None:
        """
        Initialize label-mask elastic transform.

        Args:
            tumor_alpha: Aggressive deformation strength for tumor regions
            brain_alpha: Mild deformation strength for normal brain tissue
            tumor_sigma: Smoothness for tumor deformation (lower = more local)
            brain_sigma: Smoothness for brain deformation (higher = smoother)
        """
        self.tumor_alpha = tumor_alpha
        self.brain_alpha = brain_alpha
        self.tumor_sigma = tumor_sigma
        self.brain_sigma = brain_sigma

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply segmentation-aware elastic deformation.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor

        Returns:
            Deformed image and label with tumor-focused deformation
        """
        # Convert to numpy for scipy operations
        image_np = image.numpy()
        label_np = label.numpy()

        # Detect tumor region (any label > 0)
        tumor_mask = (label_np > 0).any(axis=0)

        # Get spatial shape
        shape = label_np.shape

        # Generate two displacement fields
        tumor_displacement = self._generate_displacement_field(
            shape, self.tumor_alpha, self.tumor_sigma
        )
        brain_displacement = self._generate_displacement_field(
            shape, self.brain_alpha, self.brain_sigma
        )

        # Mix displacement fields based on tumor mask
        # Expand tumor_mask to match displacement shape
        mixed_displacement = np.zeros_like(tumor_displacement)
        for i in range(3):  # z, y, x dimensions
            mixed_displacement[i] = np.where(
                tumor_mask,
                tumor_displacement[i],
                brain_displacement[i],
            )

        # Create coordinate grid
        coordinates = self._create_coordinates(shape)

        # Apply mixed displacement
        new_coordinates = (
            coordinates[0] + mixed_displacement[0],
            coordinates[1] + mixed_displacement[1],
            coordinates[2] + mixed_displacement[2],
        )

        # Apply deformation to each channel
        deformed_image = np.zeros_like(image_np)
        for c in range(image_np.shape[0]):
            deformed_image[c] = map_coordinates(
                image_np[c],
                new_coordinates,
                order=1,
                mode="constant",
                prefilter=False,
            )

        # Apply deformation to label
        deformed_label = map_coordinates(
            label_np,
            new_coordinates,
            order=0,
            mode="constant",
            prefilter=False,
        )

        # Convert back to torch
        deformed_image = torch.from_numpy(deformed_image).float()
        deformed_label = torch.from_numpy(deformed_label).long()

        return deformed_image, deformed_label

    def _generate_displacement_field(
        self,
        shape: tuple[int, int, int],
        alpha: float,
        sigma: float,
    ) -> np.ndarray:
        """Generate smoothed random displacement field."""
        dz = gaussian_filter(np.random.randn(*shape), sigma) * alpha / 100.0
        dy = gaussian_filter(np.random.randn(*shape), sigma) * alpha / 100.0
        dx = gaussian_filter(np.random.randn(*shape), sigma) * alpha / 100.0
        return np.stack([dz, dy, dx])

    def _create_coordinates(self, shape: tuple[int, int, int]) -> tuple[np.ndarray, ...]:
        """Create coordinate grid for the given shape."""
        h, w, d = shape
        z, y, x = np.meshgrid(
            np.arange(d),
            np.arange(h),
            np.arange(w),
            indexing="ij",
        )
        return (z, y, x)

    def __repr__(self) -> str:
        return (
            f"LabelMaskElastic("
            f"tumor_alpha={self.tumor_alpha}, brain_alpha={self.brain_alpha}, "
            f"tumor_sigma={self.tumor_sigma}, brain_sigma={self.brain_sigma})"
        )


class RandomBiasField:
    """
    Apply random MRI bias field augmentation.

    Simulates the intensity inhomogeneity artifact commonly found in MRI scans
    due to magnetic field variations. This helps models become more robust to
    scanner variations and different imaging protocols.
    """

    def __init__(
        self,
        p: float = 0.3,
        coefficients: float = 0.1,
    ) -> None:
        """
        Initialize random bias field transform.

        Args:
            p: Probability of applying bias field (default: 0.3)
            coefficients: Magnitude of bias field coefficients (default: 0.1)
        """
        self.p = p
        self.coefficients = coefficients

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply random bias field to image (label is unchanged).

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor

        Returns:
            Image with bias field applied, unchanged label
        """
        if torch.rand(1).item() >= self.p:
            return image, label

        # Convert to numpy
        image_np = image.numpy()
        _, h, w, d = image_np.shape

        # Generate random bias field using low-frequency components
        # Create coordinate grids normalized to [-1, 1]
        z = np.linspace(-1, 1, d)
        y = np.linspace(-1, 1, h)
        x = np.linspace(-1, 1, w)
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")

        # Generate random coefficients for 2nd order polynomial
        bias_field = (
            self.coefficients * np.random.randn() * zz * yy
            + self.coefficients * np.random.randn() * yy * xx
            + self.coefficients * np.random.randn() * xx * zz
            + self.coefficients * np.random.randn() * zz
            + self.coefficients * np.random.randn() * yy
            + self.coefficients * np.random.randn() * xx
        )

        # Apply bias field to all channels
        biased_image = image_np * (1 + bias_field)

        # Convert back to torch
        biased_image = torch.from_numpy(biased_image).float()

        return biased_image, label

    def __repr__(self) -> str:
        return f"RandomBiasField(p={self.p}, coefficients={self.coefficients})"


class Compose:
    """
    Compose multiple transforms together.
    """

    def __init__(self, transforms: list) -> None:
        """
        Initialize composed transforms.

        Args:
            transforms: List of transform objects
        """
        self.transforms = transforms

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply all transforms sequentially.

        Args:
            image: Input image tensor
            label: Input label tensor

        Returns:
            Transformed image and label
        """
        for transform in self.transforms:
            image, label = transform(image, label)

        return image, label

    def __repr__(self) -> str:
        """String representation of composed transforms."""
        transform_names = [repr(t) for t in self.transforms]
        return "Compose([\n  " + ",\n  ".join(transform_names) + "\n])"


def get_train_transforms(p: float = 0.5) -> Compose:
    """
    Get standard training data augmentation pipeline.

    Args:
        p: Probability for augmentation operations

    Returns:
        Composed transform object
    """
    return Compose(
        [
            RandomFlip(p=p),
            RandomRotation(p=p),
        ]
    )


def get_val_transforms() -> Compose:
    """
    Get validation/test transforms (no augmentation).

    Returns:
        Composed transform object (no-op)
    """
    return Compose([])


def get_basic_transforms(p: float = 0.5) -> Compose:
    """
    Get basic augmentation pipeline (flip + rotation only).

    Args:
        p: Probability for augmentation operations

    Returns:
        Composed transform object
    """
    return Compose(
        [
            RandomFlip(p=p),
            RandomRotation(p=p),
        ]
    )


def get_standard_transforms(p: float = 0.5) -> Compose:
    """
    Get standard augmentation pipeline with elastic deformation.

    Args:
        p: Probability for augmentation operations

    Returns:
        Composed transform object
    """
    return Compose(
        [
            RandomFlip(p=p),
            RandomRotation(p=p),
            RandomElastic(p=0.3, alpha=500, sigma=20),
        ]
    )


def get_aggressive_transforms(p: float = 0.5) -> Compose:
    """
    Get aggressive augmentation pipeline with segmentation-aware transforms.

    This is the recommended configuration for best performance, based on
    the BraTS-SSA 2025 winning solution.

    Args:
        p: Probability for geometric operations

    Returns:
        Composed transform object with all augmentations
    """
    return Compose(
        [
            RandomFlip(p=p),
            RandomRotation(p=p),
            RandomBiasField(p=0.3, coefficients=0.1),
            LabelMaskElastic(
                tumor_alpha=2000,
                brain_alpha=500,
                tumor_sigma=15,
                brain_sigma=25,
            ),
        ]
    )


class LabelScaling:
    """
    Scale tumor regions to simulate tumors of varying sizes.

    Based on BraTS 2025 Task 1 winner paper: scales tumor labels and
    corresponding image regions to enhance sensitivity for small lesions.

    The transform:
    1. Detects tumor bounding box
    2. Scales the tumor region by a random factor (default 0.1-0.8)
    3. Places scaled tumor at the original center
    4. Fills vacated space with background

    Args:
        scale_range: Tuple of (min_scale, max_scale) for random scaling
        p: Probability of applying the transform
    """

    def __init__(
        self,
        scale_range: tuple[float, float] = (0.1, 0.8),
        p: float = 1.0,
    ) -> None:
        """
        Initialize label scaling transform.

        Args:
            scale_range: (min, max) scale factors for tumor shrinking
            p: Probability of applying transform (default: 1.0, always apply)
        """
        self.scale_range = scale_range
        self.p = p

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply label scaling to image and label.

        Args:
            image: (4, H, W, D) image tensor
            label: (H, W, D) label tensor

        Returns:
            Scaled image and label tensors
        """
        if torch.rand(1).item() >= self.p:
            return image, label

        tumor_mask = label > 0
        if not tumor_mask.any():
            return image, label

        coords = torch.nonzero(tumor_mask, as_tuple=False)
        bbox_min = coords.min(dim=0).values
        bbox_max = coords.max(dim=0).values + 1

        tumor_size = bbox_max - bbox_min
        center = (bbox_min + bbox_max) // 2

        if (tumor_size < 4).any():
            return image, label

        scale = np.random.uniform(*self.scale_range)

        new_size = (tumor_size.float() * scale).long()
        new_size = torch.clamp(new_size, min=2)

        h_s, w_s, d_s = bbox_min.tolist()
        h_e, w_e, d_e = bbox_max.tolist()

        tumor_label = label[h_s:h_e, w_s:w_e, d_s:d_e].clone()
        tumor_image = image[:, h_s:h_e, w_s:w_e, d_s:d_e].clone()

        tumor_label_5d = tumor_label.unsqueeze(0).unsqueeze(0).float()
        tumor_image_5d = tumor_image.unsqueeze(0)

        new_size_list = new_size.tolist()

        scaled_label = (
            torch.nn.functional.interpolate(
                tumor_label_5d,
                size=new_size_list,
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )

        scaled_image = torch.nn.functional.interpolate(
            tumor_image_5d,
            size=new_size_list,
            mode="trilinear",
            align_corners=False,
        ).squeeze(0)

        new_half = new_size // 2
        new_start = center - new_half
        new_end = new_start + new_size

        img_shape = torch.tensor(label.shape)
        new_start = torch.clamp(new_start, min=0)
        new_end = torch.clamp(new_end, max=img_shape)

        actual_size = new_end - new_start

        out_label = label.clone()
        out_image = image.clone()

        out_label[h_s:h_e, w_s:w_e, d_s:d_e] = 0

        for c in range(image.shape[0]):
            bg_mask = (label == 0) & (image[c] != 0)
            bg_mean = image[c][bg_mask].mean() if bg_mask.any() else 0
            out_image[c, h_s:h_e, w_s:w_e, d_s:d_e] = bg_mean

        ns_h, ns_w, ns_d = new_start.tolist()
        as_h, as_w, as_d = actual_size.tolist()

        scaled_label_crop = scaled_label[:as_h, :as_w, :as_d]
        scaled_image_crop = scaled_image[:, :as_h, :as_w, :as_d]

        out_label[ns_h : ns_h + as_h, ns_w : ns_w + as_w, ns_d : ns_d + as_d] = scaled_label_crop
        out_image[:, ns_h : ns_h + as_h, ns_w : ns_w + as_w, ns_d : ns_d + as_d] = scaled_image_crop

        return out_image, out_label

    def __repr__(self) -> str:
        return f"LabelScaling(scale_range={self.scale_range}, p={self.p})"


class ClassAdaptation:
    """
    Randomly adapt tumor class labels to enhance boundary generalization.

    Based on BraTS 2025 Task 1 winner paper: probabilistically modifies
    tumor subclass labels to improve model robustness to class boundaries.

    BraTS label convention (after remapping):
    - 0: Background
    - 1: NETC (Necrotic Tumor Core)
    - 2: SNFH (Peritumoral Edema / Non-enhancing)
    - 3: ET (Enhancing Tumor)

    Adaptation rules:
    - SNFH(2) → ET(3): Simulates more aggressive tumor
    - ET(3) → NETC(1): Simulates necrotic progression

    Args:
        prob: Probability of applying class adaptation
        adaptations: List of (from_class, to_class) tuples
    """

    DEFAULT_ADAPTATIONS = [
        (2, 3),
        (3, 1),
    ]

    def __init__(
        self,
        prob: float = 0.7,
        adaptations: list[tuple[int, int]] | None = None,
    ) -> None:
        """
        Initialize class adaptation transform.

        Args:
            prob: Probability of applying adaptation (default: 0.7 per paper)
            adaptations: List of (from_class, to_class) tuples
        """
        self.prob = prob
        self.adaptations = adaptations or self.DEFAULT_ADAPTATIONS

    def __call__(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply class adaptation to label.

        Args:
            image: (4, H, W, D) image tensor (unchanged)
            label: (H, W, D) label tensor

        Returns:
            Original image and adapted label
        """
        if np.random.random() >= self.prob:
            return image, label

        if not self.adaptations:
            return image, label

        from_class, to_class = self.adaptations[np.random.randint(len(self.adaptations))]

        adapted_label = label.clone()
        adapted_label[label == from_class] = to_class

        return image, adapted_label

    def __repr__(self) -> str:
        return f"ClassAdaptation(prob={self.prob}, adaptations={self.adaptations})"
