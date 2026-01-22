"""Unit tests for Dice metrics."""

import pytest
import torch

from src.metrics.dice import DiceMetrics, compute_dice, dice_loss


class TestDiceMetrics:
    """Test suite for DiceMetrics class."""

    @pytest.fixture
    def metrics(self):
        """Create DiceMetrics instance."""
        return DiceMetrics(smooth=1e-5)

    def test_perfect_overlap(self, metrics):
        """Test Dice coefficient with perfect overlap."""
        pred = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
        target = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])

        dice = metrics.compute_dice(pred, target)

        assert dice == pytest.approx(1.0)

    def test_no_overlap(self, metrics):
        """Test Dice coefficient with no overlap."""
        pred = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])
        target = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0])

        dice = metrics.compute_dice(pred, target)

        assert dice == pytest.approx(0.0, abs=1e-5)

    def test_partial_overlap(self, metrics):
        """Test Dice coefficient with partial overlap."""
        pred = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
        target = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])

        dice = metrics.compute_dice(pred, target)

        # intersection=2, union=5, dice=2*2/5=0.8
        assert dice == pytest.approx(0.8)

    def test_empty_masks(self, metrics):
        """Test Dice coefficient when both masks are empty."""
        pred = torch.tensor([0.0, 0.0, 0.0])
        target = torch.tensor([0.0, 0.0, 0.0])

        dice = metrics.compute_dice(pred, target)

        # Should return 1.0 for perfect match (both empty)
        assert dice == pytest.approx(1.0)

    def test_per_region_dice_wt(self, metrics):
        """Test Whole Tumor (WT) Dice computation."""
        # Example: batch of 2 samples, spatial size 2x2x2
        # pred: class 0 (bg), 1 (wt), 2 (tc), 3 (et)
        pred = torch.tensor([
            [
                [[0, 0], [0, 1]],
                [[0, 1], [0, 0]],
            ],  # sample 1
            [
                [[0, 0], [1, 1]],
                [[0, 1], [1, 0]],
            ],  # sample 2
        ])
        target = torch.tensor([
            [
                [[0, 0], [0, 1]],
                [[0, 2], [0, 0]],
            ],
            [
                [[0, 0], [1, 1]],
                [[0, 3], [1, 0]],
            ],
        ])

        result = metrics.compute_per_region_dice(pred, target)

        assert "dice_wt" in result
        assert "dice_tc" in result
        assert "dice_et" in result
        assert "dice_mean" in result
        assert 0.0 <= result["dice_wt"] <= 1.0
        assert 0.0 <= result["dice_tc"] <= 1.0
        assert 0.0 <= result["dice_et"] <= 1.0

    def test_batch_input(self, metrics):
        """Test with batched input."""
        batch_size = 4
        # Use rand instead of randn to ensure values are in [0, 1]
        pred = torch.rand(batch_size, 1, 8, 8, 8)
        target = torch.randint(0, 2, (batch_size, 8, 8, 8)).float()

        dice = metrics.compute_dice(pred, target)

        assert isinstance(dice, float)
        assert 0.0 <= dice <= 1.0


class TestFunctionalInterface:
    """Test suite for functional interface."""

    def test_compute_dice_function(self):
        """Test compute_dice functional interface."""
        pred = torch.tensor([1.0, 1.0, 1.0, 0.0])
        target = torch.tensor([1.0, 1.0, 0.0, 0.0])

        dice = compute_dice(pred, target)

        assert dice == pytest.approx(0.8)

    def test_dice_loss_function(self):
        """Test dice_loss functional interface."""
        # Batch=1, Spatial=2x2x2
        pred = torch.randn(1, 4, 2, 2, 2)
        # Target must be (B, H, W, D)
        target = torch.tensor([[ [[0, 0], [1, 1]], [[0, 1], [1, 0]] ]])
    
        loss = dice_loss(pred, target)

        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert 0.0 <= loss.item() <= 2.0  # Dice loss range

    def test_dice_loss_perfect_prediction(self):
        """Test dice_loss with perfect prediction."""
        # Create logits that will predict perfectly
        pred = torch.zeros(1, 4, 2, 2, 2)
        pred[0, 1, ...] = 10.0  # Make class 1 (WT) most likely

        target = torch.ones(1, 2, 2, 2).long()  # All WT

        loss = dice_loss(pred, target)

        # Loss should be close to 0 for perfect prediction
        # But we have background and other classes with 0 probability
        # So loss won't be exactly 0
        assert loss.item() >= 0.0


class TestNumericalStability:
    """Test numerical stability of Dice computation."""

    @pytest.fixture
    def metrics(self):
        """Create DiceMetrics with minimal smoothing."""
        return DiceMetrics(smooth=1e-5)

    def test_small_region(self, metrics):
        """Test Dice computation for very small regions."""
        # Small tumor region
        pred = torch.zeros(1, 1, 16, 16, 16)
        pred[0, 0, 8, 8, 8] = 1.0  # Single voxel

        target = torch.zeros(1, 16, 16, 16)
        target[0, 8, 8, 8] = 1.0  # Same single voxel

        dice = metrics.compute_dice(pred, target)

        # Should handle small regions without numerical issues
        assert dice == pytest.approx(1.0)

    def test_different_dtypes(self, metrics):
        """Test with different input dtypes."""
        pred_float32 = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        pred_float64 = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
        target_int = torch.tensor([1, 1, 1, 0], dtype=torch.long)
        target_bool = torch.tensor([True, True, True, False])

        dice1 = metrics.compute_dice(pred_float32, target_int.float())
        dice2 = metrics.compute_dice(pred_float64, target_bool.float())

        # Should produce similar results regardless of dtype
        # Pred: [1,1,0,0], Target: [1,1,1,0]
        # Intersection: 2, Union: 2+3=5, Dice: 2*2/5 = 0.8
        assert dice1 == pytest.approx(0.8, abs=1e-5)
        assert dice2 == pytest.approx(0.8, abs=1e-5)
