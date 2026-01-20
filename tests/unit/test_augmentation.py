"""Unit tests for on-the-fly augmentation."""

import pytest
import torch
import numpy as np
from src.data.onthefly_augmentation import OnTheFlyAugmentor
from src.data.transforms import LabelScaling, ClassAdaptation


class TestOnTheFlyAugmentations:
    """Test suite for data augmentation modules."""

    def test_label_scaling_shape(self):
        """Test that LabelScaling maintains image/label shapes."""
        transform = LabelScaling(scale_range=(0.5, 0.5), p=1.0)
        image = torch.rand(4, 32, 32, 32)
        label = torch.zeros(32, 32, 32).long()
        # Add a small tumor
        label[14:18, 14:18, 14:18] = 1
        
        out_image, out_label = transform(image, label)
        
        assert out_image.shape == image.shape
        assert out_label.shape == label.shape
        # Check that it didn't just return zeros if tumor was present
        assert (out_label > 0).any()

    def test_class_adaptation(self):
        """Test that ClassAdaptation correctly maps labels."""
        # Force adaptation 2 -> 3
        transform = ClassAdaptation(prob=1.0, adaptations=[(2, 3)])
        image = torch.rand(4, 16, 16, 16)
        label = torch.full((16, 16, 16), 2).long()
        
        _, out_label = transform(image, label)
        
        assert (out_label == 3).all()

    def test_augmentor_integration(self):
        """Test OnTheFlyAugmentor pipeline."""
        augmentor = OnTheFlyAugmentor(
            label_scaling=True,
            class_adaptation=True,
            multi_tumor=False, # Disable multi_tumor as it needs a dataset reference
            label_scaling_range=(0.8, 0.9),
            class_adapt_prob=1.0,
            class_adaptations=[(2, 3)] # Force 2 -> 3 adaptation
        )
        
        image = torch.rand(4, 32, 32, 32)
        label = torch.zeros(32, 32, 32).long()
        label[10:20, 10:20, 10:20] = 2 # Add SNFH(2) tumor
        
        out_image, out_label = augmentor(image, label)
        
        assert out_image.shape == image.shape
        assert out_label.shape == label.shape
        # Label should have been adapted from 2 to (likely) 3 or 1
        assert not (out_label == 2).any()
