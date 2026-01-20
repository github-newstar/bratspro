## ADDED Requirements

### Requirement: TriOrientedMamba Module

The system SHALL provide a TriOrientedMamba module that scans 3D volumes from three orthogonal orientations (D-axis, H-axis, W-axis) to capture comprehensive spatial dependencies.

#### Scenario: D-axis forward scan
- **WHEN** a 3D tensor of shape (B, C, D, H, W) is input
- **THEN** the module flattens D dimension and applies Mamba scan
- **AND** outputs a tensor of the same shape

#### Scenario: H-axis permuted scan
- **WHEN** a 3D tensor is input
- **THEN** the module permutes D and H dimensions (B, C, H, D, W)
- **AND** applies Mamba scan on the flattened H dimension
- **AND** restores original dimension order

#### Scenario: W-axis permuted scan
- **WHEN** a 3D tensor is input
- **THEN** the module permutes D and W dimensions (B, C, W, H, D)
- **AND** applies Mamba scan on the flattened W dimension
- **AND** restores original dimension order

#### Scenario: Adaptive fallback on Mac
- **WHEN** mamba-ssm is not available (Mac/CPU environment)
- **THEN** the module uses three convolution branches as fallback
- **AND** maintains the same input/output interface

### Requirement: AGFM Module

The system SHALL provide an Adaptive Gated Fusion Module (AGFM) that adaptively fuses CNN local features and Mamba global features through a learned gating mechanism.

#### Scenario: CNN branch processing
- **WHEN** input features are passed to AGFM
- **THEN** the CNN branch (DIDCModule) extracts multi-scale local features
- **AND** outputs local_feat tensor

#### Scenario: Mamba branch processing
- **WHEN** input features are passed to AGFM
- **THEN** the Mamba branch (TriOrientedMamba) extracts global context
- **AND** outputs global_feat tensor

#### Scenario: Gated fusion
- **WHEN** local_feat and global_feat are available
- **THEN** the module computes gate = sigmoid(conv([local, global]))
- **AND** outputs gate * local + (1-gate) * global

### Requirement: LMambaNet_Stage3 Architecture

The system SHALL provide LMambaNet_Stage3 model that integrates TriOrientedMamba bottleneck and AGFM-enhanced skip connections.

#### Scenario: Model initialization
- **WHEN** LMambaNet_Stage3 is created with default parameters
- **THEN** it has approximately 3.25M trainable parameters
- **AND** accepts 4-channel input (T1c, T1, T2, FLAIR)
- **AND** outputs 3-channel segmentation (ET, TC, WT)

#### Scenario: Encoder path
- **WHEN** input tensor passes through encoder
- **THEN** each encoder block applies DIDCModule followed by MaxPool
- **AND** outputs both downsampled features and skip connections

#### Scenario: TriOrientedMamba bottleneck
- **WHEN** encoded features reach bottleneck
- **THEN** DIDCModule first processes the features
- **AND** TriOrientedMamba then captures global context from three orientations

#### Scenario: AGFM-enhanced skip connections
- **WHEN** skip connections are used in decoder
- **THEN** AGFM processes each skip connection if use_agfm=True
- **AND** outputs fused local and global features

#### Scenario: Decoder path
- **WHEN** bottleneck and skip features are decoded
- **THEN** each decoder block upsamples and concatenates with skip
- **AND** applies DIDCModule for feature refinement

#### Scenario: AGFM optional
- **WHEN** LMambaNet_Stage3 is created with use_agfm=False
- **THEN** skip connections bypass AGFM
- **AND** parameter count reduces by ~1.33M

### Requirement: MONAI SegResNet Baseline

The system SHALL provide a MONAI SegResNet wrapper as a standard baseline for medical image segmentation.

#### Scenario: SegResNet initialization
- **WHEN** MonaiSegResNet is created with default parameters
- **THEN** it has approximately 2.5-4.7M parameters (depends on init_filters)
- **AND** uses MONAI's SegResNet implementation when available

#### Scenario: Fallback when MONAI unavailable
- **WHEN** MONAI is not installed
- **THEN** MonaiSegResNet uses a simple ResNet-style 3D U-Net fallback
- **AND** maintains the same input/output interface

### Requirement: Stage 3 Training Script

The system SHALL provide a training script for LMambaNet_Stage3 with support for AGFM toggle and data subset training.

#### Scenario: AGFM toggle
- **WHEN** training script is run with --no-agfm flag
- **THEN** model is created with use_agfm=False
- **AND** AGFM modules are disabled in the model

#### Scenario: Subset training
- **WHEN** training script is run with --subset flag
- **THEN** only specified fraction of data is used
- **AND** enables quick validation on Mac

#### Scenario: Gradient clipping
- **WHEN** training with AGFM enabled
- **THEN** gradients are clipped to max_norm=1.0
- **AND** prevents training instability from gated fusion

#### Scenario: Best model checkpointing
- **WHEN** validation Dice improves
- **THEN** model checkpoint is saved to best_model.ckpt
- **AND** contains model state, optimizer state, and metrics
