"""Unit tests for Modular 3D U-Net model."""

import pytest
import torch
import torch.nn as nn

from src.models.modular_unet3d import ModularUNet3D, create_stage1_model, create_stage2_model, create_stage3_model


class TestModularUNet3D:
    """Test suite for Modular 3D U-Net architecture."""

    def test_stage1_initialization(self):
        """Test Stage 1 model initialization."""
        model = create_stage1_model()
        assert model is not None
        assert isinstance(model, nn.Module)
        assert model.config['bottleneck']['type'] == 'standard'

    def test_stage2_initialization(self):
        """Test Stage 2 model initialization."""
        model = create_stage2_model()
        assert model is not None
        assert model.config['bottleneck']['type'] == 'bidirectional_mamba'

    def test_stage3_initialization(self):
        """Test Stage 3 model initialization."""
        model = create_stage3_model()
        assert model is not None
        assert model.config['bottleneck']['type'] == 'tri_oriented_mamba'
        assert model.config['skip']['type'] == 'agfm'

    def test_forward_pass_small(self):
        """Test forward pass with a small input."""
        model = create_stage1_model(init_features=8) # Use small features for speed
        x = torch.randn(1, 4, 32, 32, 32)
        output = model(x)
        assert output.shape == (1, 3, 32, 32, 32)

    def test_num_params_lightweight(self):
        """Test that Stage 1 model is indeed lightweight."""
        model = create_stage1_model(init_features=16)
        num_params = model.get_num_params()
        # Stage 1 should be around 0.8M params according to project.md
        assert num_params < 2_000_000

    def test_custom_config(self):
        """Test initialization with custom config."""
        model = ModularUNet3D(
            in_channels=1,
            out_channels=1,
            init_features=4,
            encoder_config={'type': 'standard'},
            bottleneck_config={'type': 'standard'}
        )
        x = torch.randn(1, 1, 16, 16, 16)
        output = model(x)
        assert output.shape == (1, 1, 16, 16, 16)
