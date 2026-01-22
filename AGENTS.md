# AGENTS.md - AI Assistant Guidelines for CCEXP

> 3D Brain Tumor Segmentation with Dynamic Data Augmentation

## Build & Run Commands

```bash
# Environment setup (uses uv package manager)
uv sync                          # Install dependencies
uv sync --all-extras             # Install with dev + cuda extras

# Training
uv run python scripts/train.py                    # Full training
uv run python scripts/verify_training.py          # Quick flow verification

# Testing
uv run pytest                                     # All tests with coverage
uv run pytest tests/unit/test_dice.py             # Single test file
uv run pytest tests/unit/test_dice.py::TestDiceMetrics::test_perfect_overlap  # Single test
uv run pytest -v -x                               # Verbose, stop on first failure
uv run pytest --cov=src --cov-report=term-missing # With coverage report

# Smoke tests (quick model validation)
uv run python scripts/smoke_test/run_all_smoke.py

# Code quality
uv run black .                   # Format code
uv run isort .                   # Sort imports
uv run ruff check .              # Lint
uv run ruff check . --fix        # Lint with auto-fix
uv run mypy src/                 # Type checking

# Evaluation & Visualization
uv run python scripts/evaluate.py --checkpoint experiments/checkpoints/best.ckpt
uv run tensorboard --logdir experiments/logs
```

## Code Style Guidelines

### Formatting (configured in pyproject.toml)
- **Line length**: 100 characters
- **Formatter**: Black + isort (profile="black")
- **Linter**: Ruff (rules: E, W, F, I, C, B, UP)
- **Python version**: 3.10+

### Import Order
```python
# 1. Future imports
from __future__ import annotations

# 2. Standard library
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

# 3. Third-party
import torch
import torch.nn as nn
import numpy as np
from pytorch_lightning import LightningModule

# 4. Local imports
from src.metrics.dice import DiceMetrics
from src.models.unet3d import UNet3D

# 5. Type-checking only imports (avoid circular imports)
if TYPE_CHECKING:
    from src.data.augmentation import Augmentor
```

### Naming Conventions
| Entity | Convention | Example |
|--------|-----------|---------|
| Classes | PascalCase | `UNet3D`, `BraTS2023Dataset` |
| Functions/Methods | snake_case | `compute_dice()`, `training_step()` |
| Variables | snake_case | `batch_size`, `learning_rate` |
| Constants | UPPER_SNAKE_CASE | `MODALITIES`, `NUM_CLASSES` |
| Private methods | _prefix | `_normalize_zscore()`, `_extract_patch()` |
| Files/Modules | snake_case | `unet3d.py`, `dataset.py` |

### Type Hints (Required)
```python
def compute_dice(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-5,
) -> float:
    """Compute Dice coefficient."""
    ...

# Use TypedDict for complex dict structures
class SampleDict(TypedDict):
    patient_id: str
    modalities: dict[str, str]
    seg: str
```

### Documentation Style (Google-style docstrings)
```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Forward pass through the network.

    Args:
        x: Input tensor of shape (B, C, H, W, D)

    Returns:
        Output logits of shape (B, num_classes, H, W, D)

    Raises:
        ValueError: If input dimensions are invalid
    """
```

### Error Handling
```python
# Validate parameters early
if in_channels <= 0:
    raise ValueError(f"Invalid in_channels: {in_channels}")

# Use explicit type checks
if not isinstance(config, dict):
    raise TypeError(f"Expected dict, got {type(config)}")
```

## Project Structure

```
ccexp/
├── src/                    # Source code (main package)
│   ├── models/            # Neural network architectures
│   ├── data/              # Dataset loaders, augmentation
│   ├── training/          # Lightning modules, losses
│   ├── metrics/           # Dice, Hausdorff metrics
│   └── utils/             # Visualization, checkpointing
├── scripts/               # Entry points for train/eval
│   └── smoke_test/        # Quick validation scripts
├── tests/                 # Test suite
│   └── unit/              # Unit tests (pytest)
├── experiments/           # Configs and results
│   ├── configs/           # YAML training configs
│   └── results/           # Experiment outputs
├── configs/               # Production configs
└── openspec/              # Spec-driven development
```

## Testing Patterns

### Test Structure
```python
class TestModelName:
    """Test suite description."""

    @pytest.fixture
    def model(self):
        """Create model instance for tests."""
        return MyModel()

    def test_specific_behavior(self, model):
        """Test description of expected behavior."""
        result = model.forward(input)
        assert result.shape == expected_shape
```

### Test Naming
- Files: `test_<module>.py`
- Classes: `Test<ClassName>`
- Methods: `test_<specific_behavior>`

## Domain-Specific Notes

### BraTS Dataset
- **Modalities**: t1n, t1c, t2w, t2f (4 channels)
- **Labels**: 0=background, 1=WT, 2=TC, 3=ET (remapped from 0,1,2,4)
- **Input shape**: (B, 4, 128, 128, 128)
- **Output shape**: (B, 3, 128, 128, 128)

### Key Metrics
- Dice WT (Whole Tumor): labels {1, 2, 3}
- Dice TC (Tumor Core): labels {1, 3}
- Dice ET (Enhancing Tumor): label {3}

### Training Pipeline
- Framework: PyTorch Lightning
- Loss: Combined Dice + Cross-Entropy
- Optimizer: AdamW (configurable via YAML)
- Device: MPS (Mac), CUDA (Linux)

## Common Patterns

### Model Definition
```python
class MyModel(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 3) -> None:
        super().__init__()
        # Validate inputs
        if in_channels <= 0:
            raise ValueError(f"Invalid in_channels: {in_channels}")
        # Define layers...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Forward pass with shape comments
        x = self.encoder(x)  # (B, 32, H/2, W/2, D/2)
        return x
```

### Dataset Pattern
```python
class MyDataset(Dataset):
    def __init__(self, root_dir: str, transform: Callable | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.samples = self._find_samples()

    def _find_samples(self) -> list[dict]:
        """Private method to discover samples."""
        ...

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {"image": image, "label": label, "id": sample_id}
```

## OpenSpec Integration

This project uses OpenSpec for spec-driven development. See `openspec/AGENTS.md` for:
- Creating change proposals
- Spec file format
- Validation commands

```bash
openspec list              # View active changes
openspec validate --strict # Validate specs
```
