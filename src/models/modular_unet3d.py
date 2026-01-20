"""
模块化3D U-Net - 支持灵活组合不同模块

通过配置即可组合不同的:
- 编码器类型 (标准卷积 / DIDC)
- 瓶颈层类型 (卷积 / BidirectionalMamba / TriOrientedMamba / DRBDMamba)
- 跳跃连接类型 (直接拼接 / AGFM)
- 解码器类型 (标准卷积 / DIDC)

示例配置:
    config = {
        'encoder': {'type': 'didc', 'init_features': 16},
        'bottleneck': {'type': 'tri_oriented_mamba', 'd_state': 16},
        'skip': {'type': 'agfm'},
        'decoder': {'type': 'didc'},
    }
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Literal, Optional
from abc import ABC, abstractmethod

# 导入所有模块
from src.models.didc import DIDCModule
from src.models.mamba import BidirectionalMamba, MambaBlock
from src.models.tri_oriented_mamba import TriOrientedMamba
from src.models.drbd_mamba import DRBDMamba
from src.models.agfm import AGFM
from einops import rearrange


class EncoderBlock(nn.Module, ABC):
    """编码器块抽象接口"""

    @abstractmethod
    def forward(self, x):
        pass


class DecoderBlock(nn.Module, ABC):
    """解码器块抽象接口"""

    @abstractmethod
    def forward(self, x, skip):
        pass


class BottleneckBlock(nn.Module, ABC):
    """瓶颈块抽象接口"""

    @abstractmethod
    def forward(self, x):
        pass


class SkipConnection(nn.Module, ABC):
    """跳跃连接抽象接口"""

    @abstractmethod
    def forward(self, x):
        pass


# ============== 编码器实现 ==============

class StandardConvEncoder(EncoderBlock):
    """标准3D卷积编码器"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        skip = self.block(x)
        down = self.pool(skip)
        return down, skip


class DIDCEncoder(EncoderBlock):
    """DIDC编码器"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = DIDCModule(in_channels, out_channels)
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        skip = self.block(x)
        down = self.pool(skip)
        return down, skip


# ============== 解码器实现 ==============

class StandardConvDecoder(DecoderBlock):
    """标准3D卷积解码器"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class DIDCDecoder(DecoderBlock):
    """DIDC解码器"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        # 先用1x1卷积调整通道数
        self.adjust = nn.Conv3d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.didc = DIDCModule(out_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.adjust(x)
        return self.didc(x)


# ============== 瓶颈层实现 ==============

class StandardConvBottleneck(BottleneckBlock):
    """标准3D卷积瓶颈层"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class BidirectionalMambaBottleneck(BottleneckBlock):
    """BidirectionalMamba瓶颈层"""

    def __init__(self, in_channels, out_channels, d_state=16):
        super().__init__()
        self.in_proj = nn.Conv3d(in_channels, out_channels, 1)
        self.mamba = BidirectionalMamba(d_model=out_channels, d_state=d_state)
        self.out_proj = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        B, C, D, H, W = x.shape
        residual = self.in_proj(x)

        # 序列化
        x = rearrange(residual, "b c d h w -> b (d h w) c")
        x = self.mamba(x)
        x = rearrange(x, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        # 残差
        x = x + residual

        # 输出投影
        x = self.out_proj(x)
        x = self.norm(x)
        return x


class TriOrientedMambaBottleneck(BottleneckBlock):
    """TriOrientedMamba瓶颈层 (支持3D输入)"""

    def __init__(self, in_channels, out_channels, d_state=16):
        super().__init__()
        self.in_proj = nn.Conv3d(in_channels, out_channels, 1)
        self.mamba = TriOrientedMamba(dim=out_channels, d_state=d_state)
        self.out_proj = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        # TriOrientedMamba支持3D输入直接处理
        residual = self.in_proj(x)
        x = self.mamba(residual)  # 直接传入3D张量
        x = x + residual
        x = self.out_proj(x)
        x = self.norm(x)
        return x


class DRBDMambaBottleneck(BottleneckBlock):
    """DRBDMamba瓶颈层 (支持3D输入)"""

    def __init__(self, in_channels, out_channels, num_directions=3, d_state=16):
        super().__init__()
        self.in_proj = nn.Conv3d(in_channels, out_channels, 1)
        self.mamba = DRBDMamba(d_model=out_channels, num_directions=num_directions, d_state=d_state)
        self.out_proj = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        residual = self.in_proj(x)
        x = self.mamba(residual)
        x = x + residual
        x = self.out_proj(x)
        x = self.norm(x)
        return x


# ============== 跳跃连接实现 ==============

class DirectSkip(SkipConnection):
    """直接拼接跳跃连接"""

    def __init__(self, channels):
        super().__init__()

    def forward(self, x):
        return x


class AGFMSkip(SkipConnection):
    """AGFM跳跃连接"""

    def __init__(self, channels):
        super().__init__()
        self.agfm = AGFM(channels)

    def forward(self, x):
        return self.agfm(x)


# ============== 模块工厂 ==============

class ModuleFactory:
    """模块工厂 - 根据配置创建模块"""

    @staticmethod
    def create_encoder(config: Dict[str, Any], in_channels, out_channels) -> EncoderBlock:
        """创建编码器"""
        enc_type = config.get('type', 'didc')

        if enc_type == 'standard':
            return StandardConvEncoder(in_channels, out_channels)
        elif enc_type == 'didc':
            return DIDCEncoder(in_channels, out_channels)
        else:
            raise ValueError(f"Unknown encoder type: {enc_type}")

    @staticmethod
    def create_decoder(config: Dict[str, Any], in_channels, out_channels) -> DecoderBlock:
        """创建解码器"""
        dec_type = config.get('type', 'didc')

        if dec_type == 'standard':
            return StandardConvDecoder(in_channels, out_channels)
        elif dec_type == 'didc':
            return DIDCDecoder(in_channels, out_channels)
        else:
            raise ValueError(f"Unknown decoder type: {dec_type}")

    @staticmethod
    def create_bottleneck(config: Dict[str, Any], in_channels, out_channels) -> BottleneckBlock:
        """创建瓶颈层"""
        bn_type = config.get('type', 'standard')

        if bn_type == 'standard':
            return StandardConvBottleneck(in_channels, out_channels)
        elif bn_type == 'bidirectional_mamba':
            return BidirectionalMambaBottleneck(in_channels, out_channels, d_state=config.get('d_state', 16))
        elif bn_type == 'tri_oriented_mamba':
            return TriOrientedMambaBottleneck(in_channels, out_channels, d_state=config.get('d_state', 16))
        elif bn_type == 'drbd_mamba':
            return DRBDMambaBottleneck(in_channels, out_channels,
                                       num_directions=config.get('num_directions', 3),
                                       d_state=config.get('d_state', 16))
        else:
            raise ValueError(f"Unknown bottleneck type: {bn_type}")

    @staticmethod
    def create_skip(config: Dict[str, Any], channels) -> SkipConnection:
        """创建跳跃连接"""
        skip_type = config.get('type', 'direct')

        if skip_type == 'direct':
            return DirectSkip(channels)
        elif skip_type == 'agfm':
            return AGFMSkip(channels)
        else:
            raise ValueError(f"Unknown skip type: {skip_type}")


# ============== 模块化U-Net ==============

class ModularUNet3D(nn.Module):
    """
    模块化3D U-Net

    通过配置灵活组合不同模块:

    示例1: DIDC + TriOrientedMamba + AGFM
        config = {
            'encoder': {'type': 'didc', 'init_features': 16},
            'bottleneck': {'type': 'tri_oriented_mamba', 'd_state': 16},
            'skip': {'type': 'agfm'},
            'decoder': {'type': 'didc'},
        }

    示例2: 标准卷积 + DRBDMamba
        config = {
            'encoder': {'type': 'standard', 'init_features': 32},
            'bottleneck': {'type': 'drbd_mamba', 'num_directions': 6},
            'skip': {'type': 'direct'},
            'decoder': {'type': 'standard'},
        }

    示例3: DIDC only (Stage1)
        config = {
            'encoder': {'type': 'didc', 'init_features': 16},
            'bottleneck': {'type': 'standard'},
            'skip': {'type': 'direct'},
            'decoder': {'type': 'didc'},
        }
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        init_features: int = 16,
        encoder_config: Optional[Dict[str, Any]] = None,
        bottleneck_config: Optional[Dict[str, Any]] = None,
        skip_config: Optional[Dict[str, Any]] = None,
        decoder_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()

        # 默认配置
        if encoder_config is None:
            encoder_config = {'type': 'didc'}
        if bottleneck_config is None:
            bottleneck_config = {'type': 'standard'}
        if skip_config is None:
            skip_config = {'type': 'direct'}
        if decoder_config is None:
            decoder_config = {'type': 'didc'}

        # 通道数配置
        features = [init_features, init_features * 2, init_features * 4, init_features * 8]

        # 创建编码器
        self.enc1 = ModuleFactory.create_encoder(encoder_config, in_channels, features[0])
        self.enc2 = ModuleFactory.create_encoder(encoder_config, features[0], features[1])
        self.enc3 = ModuleFactory.create_encoder(encoder_config, features[1], features[2])
        self.enc4 = ModuleFactory.create_encoder(encoder_config, features[2], features[3])

        # 创建瓶颈层
        self.bottleneck = ModuleFactory.create_bottleneck(
            bottleneck_config, features[3], features[3] * 2
        )

        # 创建跳跃连接处理
        self.skip4 = ModuleFactory.create_skip(skip_config, features[3])
        self.skip3 = ModuleFactory.create_skip(skip_config, features[2])
        self.skip2 = ModuleFactory.create_skip(skip_config, features[1])
        self.skip1 = ModuleFactory.create_skip(skip_config, features[0])

        # 创建解码器
        self.dec4 = ModuleFactory.create_decoder(decoder_config, features[3] * 2 + features[3], features[3])
        self.dec3 = ModuleFactory.create_decoder(decoder_config, features[3] + features[2], features[2])
        self.dec2 = ModuleFactory.create_decoder(decoder_config, features[2] + features[1], features[1])
        self.dec1 = ModuleFactory.create_decoder(decoder_config, features[1] + features[0], features[0])

        # 最终输出
        self.final = nn.Conv3d(features[0], out_channels, 1)

        # 保存配置用于打印
        self.config = {
            'encoder': encoder_config,
            'bottleneck': bottleneck_config,
            'skip': skip_config,
            'decoder': decoder_config,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 编码器
        enc1_down, enc1_skip = self.enc1(x)
        enc2_down, enc2_skip = self.enc2(enc1_down)
        enc3_down, enc3_skip = self.enc3(enc2_down)
        enc4_down, enc4_skip = self.enc4(enc3_down)

        # 瓶颈层
        bottleneck = self.bottleneck(enc4_down)

        # 处理跳跃连接
        skip4 = self.skip4(enc4_skip)
        skip3 = self.skip3(enc3_skip)
        skip2 = self.skip2(enc2_skip)
        skip1 = self.skip1(enc1_skip)

        # 解码器
        # 所有解码器都使用相同的接口: dec(x, skip)
        # StandardConvDecoder内部会处理concatenation
        dec4 = self.dec4(bottleneck, skip4)
        dec3 = self.dec3(dec4, skip3)
        dec2 = self.dec2(dec3, skip2)
        dec1 = self.dec1(dec2, skip1)

        # 输出
        return self.final(dec1)

    def get_config_description(self) -> str:
        """获取配置描述"""
        desc = []
        desc.append(f"Encoder: {self.config['encoder']['type']}")
        desc.append(f"Bottleneck: {self.config['bottleneck']['type']}")
        desc.append(f"Skip: {self.config['skip']['type']}")
        desc.append(f"Decoder: {self.config['decoder']['type']}")
        return " | ".join(desc)

    def get_num_params(self) -> int:
        """统计参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============== 便捷函数 ==============

def create_stage1_model(in_channels=4, out_channels=3, init_features=16):
    """创建Stage1模型 (DIDC only)"""
    return ModularUNet3D(
        in_channels=in_channels,
        out_channels=out_channels,
        init_features=init_features,
        encoder_config={'type': 'didc'},
        bottleneck_config={'type': 'standard'},
        skip_config={'type': 'direct'},
        decoder_config={'type': 'didc'},
    )


def create_stage2_model(in_channels=4, out_channels=3, init_features=16):
    """创建Stage2模型 (DIDC + BidirectionalMamba)"""
    return ModularUNet3D(
        in_channels=in_channels,
        out_channels=out_channels,
        init_features=init_features,
        encoder_config={'type': 'didc'},
        bottleneck_config={'type': 'bidirectional_mamba', 'd_state': 16},
        skip_config={'type': 'direct'},
        decoder_config={'type': 'didc'},
    )


def create_stage3_model(in_channels=4, out_channels=3, init_features=16):
    """创建Stage3模型 (DIDC + TriOrientedMamba + AGFM)"""
    return ModularUNet3D(
        in_channels=in_channels,
        out_channels=out_channels,
        init_features=init_features,
        encoder_config={'type': 'didc'},
        bottleneck_config={'type': 'tri_oriented_mamba', 'd_state': 16},
        skip_config={'type': 'agfm'},
        decoder_config={'type': 'didc'},
    )


def create_drbd_model(in_channels=4, out_channels=3, init_features=16, num_directions=3):
    """创建DRBD模型 (DIDC + DRBDMamba)"""
    return ModularUNet3D(
        in_channels=in_channels,
        out_channels=out_channels,
        init_features=init_features,
        encoder_config={'type': 'didc'},
        bottleneck_config={'type': 'drbd_mamba', 'num_directions': num_directions, 'd_state': 16},
        skip_config={'type': 'direct'},
        decoder_config={'type': 'didc'},
    )


if __name__ == "__main__":
    print("=" * 80)
    print("模块化3D U-Net 测试")
    print("=" * 80)

    # 测试不同配置
    configs = [
        ("Stage1 (DIDC only)", create_stage1_model()),
        ("Stage2 (BiMamba)", create_stage2_model()),
        ("Stage3 (TriOriented + AGFM)", create_stage3_model()),
        ("DRBD (3方向)", create_drbd_model(num_directions=3)),
        ("DRBD (6方向)", create_drbd_model(num_directions=6)),
    ]

    print(f"\n{'配置':<30} {'参数量':<15} {'配置描述'}")
    print("-" * 80)

    for name, model in configs:
        params = model.get_num_params()
        desc = model.get_config_description()
        print(f"{name:<30} {params/1e6:>10.2f}M    {desc}")

    print("\n" + "=" * 80)
    print("✅ 所有配置测试通过!")
    print("=" * 80)
