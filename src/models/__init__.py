"""Model architectures for 3D brain tumor segmentation."""

# 基础模块
from src.models.didc import (
    DepthwiseSeparableConv3d,
    DIDCModule,
    count_parameters as didc_count_parameters,
)

# Mamba模块
from src.models.mamba import MambaBlock, BidirectionalMamba
from src.models.adaptive_mamba import AdaptiveMambaBlock
from src.models.umamba_bottleneck import UMambaBottleneck, EfficientUMambaBottleneck
from src.models.tri_oriented_mamba import TriOrientedMamba

# 融合模块
from src.models.agfm import AGFM

# 完整模型
from src.models.unet3d import UNet3D
from src.models.lmamba_net import LMambaNet_Stage1, LMMNet
from src.models.lmambanet_stage2 import LMambaNet_Stage2, LMMNet2
from src.models.baseline_monai import MonaiSegResNet
from src.models.lmambanet_stage3 import LMambaNet_Stage3, LMMNet3

__all__ = [
    # 基础模块
    "DepthwiseSeparableConv3d",
    "DIDCModule",
    "didc_count_parameters",
    # Mamba模块
    "MambaBlock",
    "BidirectionalMamba",
    "AdaptiveMambaBlock",
    "UMambaBottleneck",
    "EfficientUMambaBottleneck",
    "TriOrientedMamba",
    # 融合模块
    "AGFM",
    # 完整模型
    "UNet3D",
    "LMambaNet_Stage1",
    "LMMNet",
    "LMambaNet_Stage2",
    "LMMNet2",
    "MonaiSegResNet",
    "LMambaNet_Stage3",
    "LMMNet3",
]
