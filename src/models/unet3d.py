"""
3D U-Net Architecture for Brain Tumor Segmentation

Classic encoder-decoder architecture with skip connections for 3D medical image segmentation.
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv3D(nn.Module):
    """
    Two consecutive 3x3x3 convolutions with ReLU activation.

    This is the basic building block of the U-Net architecture.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """
        Initialize double convolution block.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
        """
        super().__init__()

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply double convolution."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x


class EncoderBlock(nn.Module):
    """
    Encoder block with downsampling.

    Performs double convolution followed by 2x2x2 max pooling.
    Returns both the pooled output (for next layer) and the pre-pooled feature map (for skip connection).
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """
        Initialize encoder block.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
        """
        super().__init__()

        self.double_conv = DoubleConv3D(in_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Apply encoder operations: conv -> pool.

        Returns:
            Tuple of (pooled_output, pre_pooled_features)
            - pooled_output: Downsampled feature map for next encoder stage
            - pre_pooled_features: Feature map before pooling (for skip connection)
        """
        x = self.double_conv(x)
        skip = x  # Save before pooling for skip connection
        x = self.pool(x)
        return x, skip


class DecoderBlock(nn.Module):
    """
    Decoder block with upsampling and skip connection.

    Performs upsampling, concatenation with skip connection, and double convolution.
    """

    def __init__(self, in_channels: int, out_channels: int, skip_channels: int) -> None:
        """
        Initialize decoder block.

        Args:
            in_channels: Number of input channels (from lower layer)
            out_channels: Number of output channels
            skip_channels: Number of channels from skip connection
        """
        super().__init__()

        self.up = nn.ConvTranspose3d(
            in_channels,
            in_channels // 2,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConv3D(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Apply decoder operations: upsample -> concat -> conv.

        Args:
            x: Input feature map from lower layer
            skip: Skip connection from encoder

        Returns:
            Output feature map
        """
        x = self.up(x)
        # Handle size mismatch by padding
        diff_d = skip.shape[2] - x.shape[2]
        diff_h = skip.shape[3] - x.shape[3]
        diff_w = skip.shape[4] - x.shape[4]

        # F.pad order for 3D: [W_left, W_right, H_top, H_bottom, D_front, D_back]
        x = F.pad(x, [
            diff_w // 2, diff_w - diff_w // 2,  # Width
            diff_h // 2, diff_h - diff_h // 2,  # Height
            diff_d // 2, diff_d - diff_d // 2,  # Depth
        ])

        # Concatenate along channel dimension
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x


class UNet3D(nn.Module):
    """
    3D U-Net for brain tumor segmentation.

    Architecture:
    - Encoder: 4 downsampling stages (32, 64, 128, 256 channels)
    - Bottleneck: 512 channels
    - Decoder: 4 upsampling stages (256, 128, 64, 32 channels)
    - Skip connections between encoder and decoder

    Input: (B, 4, 128, 128, 128) - 4 modalities
    Output: (B, 3, 128, 128, 128) - 3 classes (WT, TC, ET)
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        init_features: int = 32,
    ) -> None:
        """
        Initialize 3D U-Net.

        Args:
            in_channels: Number of input modalities (default: 4 for BraTS)
            out_channels: Number of output classes (default: 3 for WT/TC/ET)
            init_features: Number of features in first layer (default: 32)
        """
        super().__init__()

        # Validate input parameters
        if in_channels <= 0:
            raise ValueError(f"Invalid in_channels: {in_channels}")
        if out_channels <= 0:
            raise ValueError(f"Invalid out_channels: {out_channels}")

        # Encoder
        self.enc1 = EncoderBlock(in_channels, init_features)
        self.enc2 = EncoderBlock(init_features, init_features * 2)
        self.enc3 = EncoderBlock(init_features * 2, init_features * 4)
        self.enc4 = EncoderBlock(init_features * 4, init_features * 8)

        # Bottleneck
        self.bottleneck = DoubleConv3D(init_features * 8, init_features * 16)

        # Decoder
        self.dec4 = DecoderBlock(init_features * 16, init_features * 8, init_features * 8)
        self.dec3 = DecoderBlock(init_features * 8, init_features * 4, init_features * 4)
        self.dec2 = DecoderBlock(init_features * 4, init_features * 2, init_features * 2)
        self.dec1 = DecoderBlock(init_features * 2, init_features, init_features)

        # Final output layer (1x1x1 conv to get num_classes)
        self.final = nn.Conv3d(init_features, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through 3D U-Net.

        Args:
            x: Input tensor of shape (B, in_channels, H, W, D)

        Returns:
            Output logits of shape (B, out_channels, H, W, D)
        """
        # Encoder with skip connections
        enc1_down, enc1_skip = self.enc1(x)  # -> (B, 32, H/2, W/2, D/2), (B, 32, H, W, D)
        enc2_down, enc2_skip = self.enc2(enc1_down)  # -> (B, 64, H/4, W/4, D/4), (B, 64, H/2, W/2, D/2)
        enc3_down, enc3_skip = self.enc3(enc2_down)  # -> (B, 128, H/8, W/8, D/8), (B, 128, H/4, W/4, D/4)
        enc4_down, enc4_skip = self.enc4(enc3_down)  # -> (B, 256, H/16, W/16, D/16), (B, 256, H/8, W/8, D/8)

        # Bottleneck
        bottleneck = self.bottleneck(enc4_down)  # -> (B, 512, H/16, W/16, D/16)

        # Decoder with skip connections
        dec4 = self.dec4(bottleneck, enc4_skip)  # -> (B, 256, H/8, W/8, D/8)
        dec3 = self.dec3(dec4, enc3_skip)  # -> (B, 128, H/4, W/4, D/4)
        dec2 = self.dec2(dec3, enc2_skip)  # -> (B, 64, H/2, W/2, D/2)
        dec1 = self.dec1(dec2, enc1_skip)  # -> (B, 32, H, W, D)

        # Final output layer
        out = self.final(dec1)  # -> (B, 3, H, W, D)

        return out

    def get_num_params(self) -> int:
        """
        Count the total number of trainable parameters.

        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_size_mb(self) -> float:
        """
        Calculate model size in megabytes.

        Returns:
            Model size in MB
        """
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        return param_size / (1024 * 1024)


def count_flops(model: nn.Module, input_shape: tuple) -> int:
    """
    Count FLOPs (floating point operations) for a model.

    This is a rough estimation for 3D CNNs.

    Args:
        model: PyTorch model
        input_shape: Input tensor shape (C, H, W, D)

    Returns:
        Estimated FLOPs
    """
    # This is a simplified FLOP estimation
    # For accurate FLOPs, consider using torchprofile or fvcore
    from thop import profile

    # Create dummy input
    dummy_input = torch.randn(1, *input_shape)

    # Profile with thop (if available)
    try:
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        return flops
    except Exception:
        # Fallback to manual estimation
        # Very rough estimate: ~2 FLOPs per multiply-add
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return num_params * 2
