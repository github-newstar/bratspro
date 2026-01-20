"""GAN-based synthetic tumor generator for on-the-fly augmentation.

Based on GliGAN architecture (BraTS 2024 solution).
Provides unified interface for generating synthetic tumors using pre-trained GAN models.

Phase 2 Implementation:
- GliGANLabelGenerator: Generates random tumor label masks from noise
- GliGANTumorGenerator: Generates tumor images conditioned on labels
- SyntheticTumorGenerator: High-level API combining both generators
- MockGenerator: Testing mock without trained weights
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    pass


# =============================================================================
# GliGAN Label Generator Network (from LabelGAN.py)
# =============================================================================
class _LabelGenerator(nn.Module):
    """Label generator network: noise -> 3-channel tumor label mask.

    Architecture: TransposeConv3D-based upsampling from 100-dim noise.
    Output: (3, 64, 64, 64) -> upsampled to (3, 96, 96, 96)
    """

    def __init__(self, noise_dim: int = 100, channel: int = 64, out_channels: int = 3) -> None:
        super().__init__()
        _c = channel

        self.leaky_relu = nn.LeakyReLU()
        self.noise_dim = noise_dim

        self.tp_conv1 = nn.ConvTranspose3d(
            noise_dim, _c * 8, kernel_size=4, stride=1, padding=0, bias=False
        )
        self.bn1 = nn.InstanceNorm3d(_c * 8)

        self.tp_conv2 = nn.Conv3d(_c * 8, _c * 4, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.InstanceNorm3d(_c * 4)

        self.tp_conv3 = nn.Conv3d(_c * 4, _c * 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.InstanceNorm3d(_c * 2)

        self.tp_conv4 = nn.Conv3d(_c * 2, _c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.InstanceNorm3d(_c)

        self.tp_conv5 = nn.Conv3d(_c, out_channels, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        """Generate label mask from noise.

        Args:
            noise: (B, 100) noise vector

        Returns:
            (B, 3, 64, 64, 64) label mask
        """
        noise = noise.view(-1, self.noise_dim, 1, 1, 1)
        h = self.tp_conv1(noise)
        h = self.leaky_relu(self.bn1(h))

        h = F.interpolate(h, scale_factor=2)
        h = self.tp_conv2(h)
        h = self.leaky_relu(self.bn2(h))

        h = F.interpolate(h, scale_factor=2)
        h = self.tp_conv3(h)
        h = self.leaky_relu(self.bn3(h))

        h = F.interpolate(h, scale_factor=2)
        h = self.tp_conv4(h)
        h = self.leaky_relu(self.bn4(h))

        h = F.interpolate(h, scale_factor=2)
        h = self.tp_conv5(h)

        return torch.tanh(h)


# =============================================================================
# Abstract Base Classes
# =============================================================================
class BaseLabelGenerator(ABC):
    """Abstract base class for label generators."""

    @abstractmethod
    def generate(self, batch_size: int = 1) -> torch.Tensor:
        """Generate tumor label mask.

        Args:
            batch_size: Number of samples to generate

        Returns:
            (B, H, W, D) integer label tensor with values in {0, 1, 2, 3}
            - 0: Background
            - 1: NETC (Necrotic Tumor Core)
            - 2: SNFH (Peritumoral Edema)
            - 3: ET (Enhancing Tumor)
        """
        pass


class BaseTumorGenerator(ABC):
    """Abstract base class for tumor image generators."""

    @abstractmethod
    def generate(
        self,
        label: torch.Tensor,
        healthy_scan: torch.Tensor,
    ) -> torch.Tensor:
        """Generate tumor image from label and healthy scan.

        Args:
            label: (3, 96, 96, 96) one-hot label mask
            healthy_scan: (4, 96, 96, 96) healthy MRI scan (4 modalities)

        Returns:
            (4, 96, 96, 96) scan with synthetic tumor
        """
        pass


# =============================================================================
# GliGAN Label Generator Wrapper
# =============================================================================
class GliGANLabelGenerator(BaseLabelGenerator):
    """GliGAN Label Generator wrapper.

    Generates random tumor label masks from noise using pre-trained generator.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cpu",
        noise_dim: int = 100,
    ) -> None:
        """Initialize label generator.

        Args:
            model_path: Path to pre-trained weights (optional)
            device: Device to run on
            noise_dim: Dimension of noise vector
        """
        self.device = device
        self.noise_dim = noise_dim

        self.model = _LabelGenerator(noise_dim=noise_dim, out_channels=3)
        self.model.to(device)
        self.model.eval()

        if model_path is not None:
            self._load_weights(model_path)

    def _load_weights(self, model_path: str | Path) -> None:
        """Load pre-trained weights."""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model weights not found: {model_path}")

        state_dict = torch.load(model_path, map_location=self.device)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        self.model.load_state_dict(state_dict)

    @torch.no_grad()
    def generate(self, batch_size: int = 1) -> torch.Tensor:
        """Generate tumor label mask.

        Args:
            batch_size: Number of samples to generate

        Returns:
            (B, 96, 96, 96) integer label tensor
        """
        noise = torch.randn(batch_size, self.noise_dim, device=self.device)
        raw_output = self.model(noise)  # (B, 3, 64, 64, 64)

        # Upsample to 96x96x96
        upsampled = F.interpolate(
            raw_output,
            size=(96, 96, 96),
            mode="trilinear",
            align_corners=False,
        )

        # Convert to integer labels using BraTS convention
        labels = self._convert_to_brats_labels(upsampled)

        return labels

    def _convert_to_brats_labels(self, raw_output: torch.Tensor) -> torch.Tensor:
        """Convert 3-channel output to BraTS integer labels.

        GliGAN output channels:
        - Channel 0: NETC region (value 1)
        - Channel 1: SNFH region (value 2)
        - Channel 2: ET region (value 3)

        Args:
            raw_output: (B, 3, H, W, D) raw generator output

        Returns:
            (B, H, W, D) integer labels
        """
        batch_size = raw_output.shape[0]
        spatial_shape = raw_output.shape[2:]

        # Binarize each channel
        ch0 = (raw_output[:, 0] > 0).float()  # NETC
        ch1 = (raw_output[:, 1] > 0).float()  # SNFH
        ch2 = (raw_output[:, 2] > 0).float()  # ET

        # Sum channels to determine overlap
        overlap_sum = ch0 + ch1 + ch2

        # Initialize label tensor
        labels = torch.zeros(batch_size, *spatial_shape, device=raw_output.device, dtype=torch.long)

        # Apply BraTS label convention (same as GliGAN inference code)
        # Single channel activations
        labels[(overlap_sum == 1) & (ch0 > 0)] = 1  # NETC only
        labels[(overlap_sum == 1) & (ch1 > 0)] = 2  # SNFH only
        labels[(overlap_sum == 1) & (ch2 > 0)] = 3  # ET only

        # Multi-channel activations (follow GliGAN convention)
        labels[overlap_sum == 2] = 1  # Two channels -> NETC
        labels[overlap_sum == 3] = 3  # All three -> ET
        labels[(overlap_sum >= 4) | (overlap_sum < 0)] = 2  # Edge cases -> SNFH

        return labels


# =============================================================================
# GliGAN Tumor Generator Wrapper
# =============================================================================
class GliGANTumorGenerator(BaseTumorGenerator):
    """GliGAN Tumor Generator wrapper.

    Uses SwinUNETR to generate tumor images conditioned on labels.
    Requires one model per modality (t1, t1ce, t2, flair).
    """

    def __init__(
        self,
        model_paths: dict[str, str | Path] | None = None,
        device: str = "cpu",
        feature_size: int = 48,
    ) -> None:
        """Initialize tumor generator.

        Args:
            model_paths: Dict mapping modality names to model paths
                         e.g., {"t1": "path/to/t1.pt", "t1ce": "path/to/t1ce.pt", ...}
            device: Device to run on
            feature_size: SwinUNETR feature size
        """
        self.device = device
        self.feature_size = feature_size
        self.modalities = ["t1", "t1ce", "t2", "flair"]
        self.generators: dict[str, nn.Module] = {}

        # Try to import SwinUNETR from monai
        try:
            from monai.networks.nets import SwinUNETR

            self._swin_available = True
        except ImportError:
            self._swin_available = False

        if model_paths is not None:
            self._load_generators(model_paths)

    def _load_generators(self, model_paths: dict[str, str | Path]) -> None:
        """Load pre-trained generators for each modality."""
        if not self._swin_available:
            raise ImportError("MONAI is required for SwinUNETR. Install with: pip install monai")

        from monai.networks.nets import SwinUNETR

        for modality in self.modalities:
            if modality not in model_paths:
                raise ValueError(f"Missing model path for modality: {modality}")

            path = Path(model_paths[modality])
            if not path.exists():
                raise FileNotFoundError(f"Model weights not found: {path}")

            generator = SwinUNETR(
                img_size=(96, 96, 96),
                in_channels=4,  # 3 label channels + 1 noisy scan
                out_channels=1,
                feature_size=self.feature_size,
                use_checkpoint=False,
            )

            state_dict = torch.load(path, map_location=self.device)
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            generator.load_state_dict(state_dict)
            generator.to(self.device)
            generator.eval()

            self.generators[modality] = generator

    @torch.no_grad()
    def generate(
        self,
        label: torch.Tensor,
        healthy_scan: torch.Tensor,
    ) -> torch.Tensor:
        """Generate tumor images from label and healthy scan.

        Args:
            label: (3, 96, 96, 96) one-hot label mask
            healthy_scan: (4, 96, 96, 96) healthy scan (t1, t1ce, t2, flair)

        Returns:
            (4, 96, 96, 96) scan with synthetic tumor
        """
        if not self.generators:
            raise RuntimeError("No generators loaded. Provide model_paths during init.")

        result = torch.zeros_like(healthy_scan)

        # Process each modality
        for i, modality in enumerate(self.modalities):
            # Add Gaussian noise to tumor region
            noisy_scan = self._add_tumor_noise(
                healthy_scan[i : i + 1],
                label,
            )

            # Concatenate noisy scan with label
            gen_input = torch.cat([noisy_scan, label.unsqueeze(0)], dim=0)  # (4, 96, 96, 96)
            gen_input = gen_input.unsqueeze(0)  # (1, 4, 96, 96, 96)

            # Generate tumor
            generated = self.generators[modality](gen_input)
            generated = generated.squeeze(0)  # (1, 96, 96, 96)

            # Apply intensity correction
            corrected = self._correct_intensity(
                generated.squeeze(0),
                healthy_scan[i],
                label,
            )

            result[i] = corrected

        return result

    def _add_tumor_noise(
        self,
        scan: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        """Add Gaussian noise to tumor region."""
        # Create tumor mask from label (any non-zero value)
        tumor_mask = (label.sum(dim=0) > 0).float()

        # Normalize scan to [-1, 1]
        scan_norm = self._normalize(scan.squeeze(0))

        # Add noise to tumor region
        noise = torch.randn_like(scan_norm)
        noisy = torch.where(
            tumor_mask > 0,
            noise,
            scan_norm,
        )

        return noisy.unsqueeze(0)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize to [-1, 1] range."""
        x_min, x_max = x.min(), x.max()
        if x_max - x_min < 1e-8:
            return x
        return 2 * (x - x_min) / (x_max - x_min) - 1

    def _correct_intensity(
        self,
        generated: torch.Tensor,
        healthy: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        """Apply linear interpolation to match intensity with surrounding tissue."""
        tumor_mask = label.sum(dim=0) > 0
        non_tumor_mask = ~tumor_mask & (healthy > 0.1)

        if non_tumor_mask.sum() < 10:
            return generated

        # Get border voxels for intensity matching
        x_healthy = healthy[non_tumor_mask].flatten()
        x_generated = generated[non_tumor_mask].flatten()

        if len(x_healthy) == 0 or len(x_generated) == 0:
            return generated

        # Simple linear regression for intensity correction
        # y = mx + b where y is target (healthy), x is generated
        x_mean = x_generated.mean()
        y_mean = x_healthy.mean()

        x_centered = x_generated - x_mean
        y_centered = x_healthy - y_mean

        numerator = (x_centered * y_centered).sum()
        denominator = (x_centered * x_centered).sum()

        if denominator.abs() < 1e-8:
            return generated

        m = numerator / denominator
        b = y_mean - m * x_mean

        corrected = m * generated + b
        corrected = torch.clamp(corrected, min=0)

        # Keep background as 0
        corrected[healthy == 0] = 0

        return corrected


# =============================================================================
# Mock Generator for Testing
# =============================================================================
class MockLabelGenerator(BaseLabelGenerator):
    """Mock label generator for testing without trained weights."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def generate(self, batch_size: int = 1) -> torch.Tensor:
        """Generate mock tumor label mask (simple ellipsoid).

        Returns:
            (B, 96, 96, 96) integer label tensor
        """
        labels = torch.zeros(batch_size, 96, 96, 96, dtype=torch.long, device=self.device)

        for b in range(batch_size):
            # Create random ellipsoid tumor
            center = torch.tensor([48, 48, 48]) + torch.randint(-20, 20, (3,))
            radii = torch.randint(8, 20, (3,))

            # Create coordinate grids
            z, y, x = torch.meshgrid(
                torch.arange(96),
                torch.arange(96),
                torch.arange(96),
                indexing="ij",
            )

            # Compute normalized distances
            dist = (
                ((x - center[0]).float() / radii[0]) ** 2
                + ((y - center[1]).float() / radii[1]) ** 2
                + ((z - center[2]).float() / radii[2]) ** 2
            )

            # Assign labels based on distance (nested structure)
            labels[b][dist < 1.0] = 2  # SNFH (outer)
            labels[b][dist < 0.6] = 1  # NETC (middle)
            labels[b][dist < 0.3] = 3  # ET (core)

        return labels


class MockTumorGenerator(BaseTumorGenerator):
    """Mock tumor generator for testing without trained weights."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def generate(
        self,
        label: torch.Tensor,
        healthy_scan: torch.Tensor,
    ) -> torch.Tensor:
        """Generate mock tumor by blending labels into healthy scan.

        Simply adds intensity variations based on label classes.
        """
        result = healthy_scan.clone()

        # Create tumor mask
        if label.dim() == 4:
            # One-hot format (3, H, W, D)
            tumor_mask = label.sum(dim=0) > 0
        else:
            # Integer format (H, W, D)
            tumor_mask = label > 0

        # Add synthetic tumor intensities per modality
        intensity_scales = {
            1: [0.8, 0.6, 0.9, 1.0],  # NETC
            2: [1.1, 1.0, 1.2, 1.3],  # SNFH
            3: [1.3, 1.5, 1.1, 0.9],  # ET
        }

        for label_val, scales in intensity_scales.items():
            if label.dim() == 4:
                mask = label[label_val - 1] > 0
            else:
                mask = label == label_val

            for c, scale in enumerate(scales):
                if mask.any():
                    base_intensity = (
                        healthy_scan[c][mask].mean() if healthy_scan[c][mask].numel() > 0 else 0.5
                    )
                    noise = torch.randn_like(result[c][mask]) * 0.1
                    result[c][mask] = base_intensity * scale + noise

        return result


# =============================================================================
# High-Level Synthetic Tumor Generator
# =============================================================================
class SyntheticTumorGenerator:
    """High-level API for generating synthetic tumors.

    Combines label generation and tumor synthesis into a single interface.
    Can use either real GliGAN models or mock generators for testing.
    """

    def __init__(
        self,
        label_generator: BaseLabelGenerator | None = None,
        tumor_generator: BaseTumorGenerator | None = None,
        use_mock: bool = False,
        device: str = "cpu",
    ) -> None:
        """Initialize synthetic tumor generator.

        Args:
            label_generator: Label generator instance
            tumor_generator: Tumor generator instance
            use_mock: If True, use mock generators for testing
            device: Device to run on
        """
        self.device = device

        if use_mock or (label_generator is None and tumor_generator is None):
            self.label_generator = MockLabelGenerator(device=device)
            self.tumor_generator = MockTumorGenerator(device=device)
        else:
            if label_generator is None:
                raise ValueError("label_generator required when use_mock=False")
            if tumor_generator is None:
                raise ValueError("tumor_generator required when use_mock=False")
            self.label_generator = label_generator
            self.tumor_generator = tumor_generator

    @classmethod
    def from_pretrained(
        cls,
        label_model_path: str | Path,
        tumor_model_paths: dict[str, str | Path],
        device: str = "cpu",
    ) -> "SyntheticTumorGenerator":
        """Create generator from pre-trained model paths.

        Args:
            label_model_path: Path to label generator weights
            tumor_model_paths: Dict mapping modalities to tumor generator paths
            device: Device to run on

        Returns:
            Configured SyntheticTumorGenerator instance
        """
        label_gen = GliGANLabelGenerator(model_path=label_model_path, device=device)
        tumor_gen = GliGANTumorGenerator(model_paths=tumor_model_paths, device=device)
        return cls(label_generator=label_gen, tumor_generator=tumor_gen, device=device)

    @classmethod
    def mock(cls, device: str = "cpu") -> "SyntheticTumorGenerator":
        """Create mock generator for testing.

        Args:
            device: Device to run on

        Returns:
            Mock SyntheticTumorGenerator instance
        """
        return cls(use_mock=True, device=device)

    def generate_label(self, batch_size: int = 1) -> torch.Tensor:
        """Generate synthetic tumor label.

        Args:
            batch_size: Number of labels to generate

        Returns:
            (B, 96, 96, 96) integer label tensor
        """
        return self.label_generator.generate(batch_size)

    def generate_tumor(
        self,
        label: torch.Tensor,
        healthy_scan: torch.Tensor,
    ) -> torch.Tensor:
        """Generate tumor image from label.

        Args:
            label: Integer label tensor (H, W, D) or one-hot (3, H, W, D)
            healthy_scan: (4, H, W, D) healthy MRI scan

        Returns:
            (4, H, W, D) scan with synthetic tumor
        """
        # Convert integer label to one-hot if needed
        if label.dim() == 3:
            label_onehot = self._to_onehot(label)
        else:
            label_onehot = label

        return self.tumor_generator.generate(label_onehot, healthy_scan)

    def generate(
        self,
        healthy_scan: torch.Tensor,
        use_label: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate synthetic tumor and insert into healthy scan.

        Args:
            healthy_scan: (4, H, W, D) healthy MRI scan
            use_label: Optional pre-generated label to use

        Returns:
            Tuple of (augmented_scan, label)
        """
        if use_label is not None:
            label = use_label
        else:
            label = self.generate_label(batch_size=1).squeeze(0)

        # For non-96 sizes, crop healthy scan, generate, then paste back
        original_shape = healthy_scan.shape[1:]
        if original_shape != (96, 96, 96):
            # Find valid crop region and process
            return self._generate_with_resize(healthy_scan, label)

        tumor_scan = self.generate_tumor(label, healthy_scan)
        return tumor_scan, label

    def _generate_with_resize(
        self,
        healthy_scan: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Handle non-96 input sizes by cropping and pasting."""
        # Simple center crop to 96x96x96
        h, w, d = healthy_scan.shape[1:]
        ch, cw, cd = h // 2, w // 2, d // 2

        crop_h = slice(max(0, ch - 48), min(h, ch + 48))
        crop_w = slice(max(0, cw - 48), min(w, cw + 48))
        crop_d = slice(max(0, cd - 48), min(d, cd + 48))

        cropped = healthy_scan[:, crop_h, crop_w, crop_d]

        # Pad if needed
        pad_h = 96 - cropped.shape[1]
        pad_w = 96 - cropped.shape[2]
        pad_d = 96 - cropped.shape[3]

        if pad_h > 0 or pad_w > 0 or pad_d > 0:
            cropped = F.pad(
                cropped,
                (0, pad_d, 0, pad_w, 0, pad_h),
                mode="constant",
                value=0,
            )

        # Generate tumor
        tumor_crop = self.generate_tumor(label, cropped)

        # Create output with original size
        result = healthy_scan.clone()
        result_label = torch.zeros(h, w, d, dtype=label.dtype, device=label.device)

        # Paste back (accounting for padding)
        actual_h = min(96, 96 - pad_h)
        actual_w = min(96, 96 - pad_w)
        actual_d = min(96, 96 - pad_d)

        result[:, crop_h, crop_w, crop_d] = tumor_crop[:, :actual_h, :actual_w, :actual_d]
        result_label[crop_h, crop_w, crop_d] = label[:actual_h, :actual_w, :actual_d]

        return result, result_label

    def _to_onehot(self, label: torch.Tensor) -> torch.Tensor:
        """Convert integer labels to one-hot format.

        Args:
            label: (H, W, D) integer labels

        Returns:
            (3, H, W, D) one-hot tensor
        """
        onehot = torch.zeros(3, *label.shape, device=label.device, dtype=torch.float32)
        onehot[0] = (label == 1).float()  # NETC
        onehot[1] = (label == 2).float()  # SNFH
        onehot[2] = (label == 3).float()  # ET
        return onehot
