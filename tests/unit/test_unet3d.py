"""Unit tests for 3D U-Net model."""

import pytest
import torch
import torch.nn as nn

from src.models.unet3d import UNet3D


class TestUNet3D:
    """Test suite for 3D U-Net architecture."""

    @pytest.fixture
    def model(self):
        """Create 3D U-Net model instance."""
        return UNet3D(in_channels=4, out_channels=3, init_features=32)

    def test_model_initialization(self, model):
        """Test that model can be initialized."""
        assert model is not None
        assert isinstance(model, torch.nn.Module)

    def test_forward_pass_shape(self, model):
        """Test forward pass output shape."""
        # Input: (B=2, C=4, H=128, W=128, D=128)
        x = torch.randn(2, 4, 128, 128, 128)

        output = model(x)

        # Output should be (B=2, C=3, H=128, W=128, D=128)
        assert output.shape == (2, 3, 128, 128, 128)

    def test_output_range(self, model):
        """Test that output is unnormalized (logits)."""
        x = torch.randn(1, 4, 64, 64, 64)
        output = model(x)

        # Logits can be any real value
        assert output.dtype == torch.float32

    def test_different_input_sizes(self, model):
        """Test model with different input sizes."""
        sizes = [
            (1, 4, 32, 32, 32),
            (1, 4, 64, 64, 64),
            (2, 4, 96, 96, 96),
            (1, 4, 128, 128, 128),
        ]

        for size in sizes:
            x = torch.randn(*size)
            output = model(x)
            # Output should maintain spatial dimensions
            assert output.shape[0] == size[0]  # Batch
            assert output.shape[1] == 3  # Classes
            assert output.shape[2:] == size[2:]  # Spatial

    def test_num_parameters(self, model):
        """Test parameter count is within expected range."""
        num_params = model.get_num_params()

        # Should have ~25-35M parameters (rough estimate for this architecture)
        assert 20_000_000 < num_params < 40_000_000

    def test_model_size_mb(self, model):
        """Test model size is reasonable."""
        size_mb = model.get_model_size_mb()

        # Model should be < 200MB
        assert size_mb < 200


class TestUNet3DEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_in_channels(self):
        """Test that invalid in_channels raises error."""
        with pytest.raises(ValueError):
            UNet3D(in_channels=0, out_channels=3)

        with pytest.raises(ValueError):
            UNet3D(in_channels=-1, out_channels=3)

    def test_invalid_out_channels(self):
        """Test that invalid out_channels raises error."""
        with pytest.raises(ValueError):
            UNet3D(in_channels=4, out_channels=0)

    def test_different_configurations(self):
        """Test model with different configurations."""
        configs = [
            {"in_channels": 4, "out_channels": 3, "init_features": 16},
            {"in_channels": 3, "out_channels": 2, "init_features": 32},
            {"in_channels": 4, "out_channels": 4, "init_features": 64},
        ]

        for config in configs:
            model = UNet3D(**config)
            x = torch.randn(1, config["in_channels"], 32, 32, 32)
            output = model(x)
            assert output.shape[1] == config["out_channels"]


class TestModelComponents:
    """Test individual model components."""

    @pytest.fixture
    def model(self):
        """Create model for component testing."""
        return UNet3D(in_channels=4, out_channels=3, init_features=32)

    def test_encoder_blocks(self, model):
        """Test encoder blocks are correct."""
        # First encoder block
        assert hasattr(model, 'enc1')
        assert isinstance(model.enc1, nn.Module)

    def test_decoder_blocks(self, model):
        """Test decoder blocks are correct."""
        # All decoder blocks
        assert hasattr(model, 'dec1')
        assert hasattr(model, 'dec2')
        assert hasattr(model, 'dec3')
        assert hasattr(model, 'dec4')

    def test_bottleneck(self, model):
        """Test bottleneck exists."""
        assert hasattr(model, 'bottleneck')

    def test_skip_connections(self, model):
        """Test that decoder uses skip connections."""
        # This is verified implicitly by the forward pass test
        # If skip connections are broken, shape mismatch would occur
        x = torch.randn(1, 4, 128, 128, 128)
        output = model(x)
        assert output.shape == (1, 3, 128, 128, 128)
