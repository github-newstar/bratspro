# 模块化3D U-Net 架构设计文档

## 📐 架构概述

整个实验采用**充分解耦**的模块化设计，支持灵活组合不同模块进行对比实验。

## 🏗️ 模块层级结构

```
ModularUNet3D (统一模型接口)
    │
    ├── EncoderBlock (编码器抽象)
    │   ├── StandardConvEncoder (标准3D卷积)
    │   └── DIDCEncoder (DIDC轻量化卷积)
    │
    ├── BottleneckBlock (瓶颈层抽象)
    │   ├── StandardConvBottleneck (标准卷积)
    │   ├── BidirectionalMambaBottleneck (双向Mamba)
    │   ├── TriOrientedMambaBottleneck (三向Mamba)
    │   └── DRBDMambaBottleneck (DRBD-Mamba)
    │
    ├── SkipConnection (跳跃连接抽象)
    │   ├── DirectSkip (直接拼接)
    │   └── AGFMSkip (AGFM融合)
    │
    └── DecoderBlock (解码器抽象)
        ├── StandardConvDecoder (标准3D卷积)
        └── DIDCDecoder (DIDC轻量化卷积)
```

## 🔧 模块工厂模式

```python
class ModuleFactory:
    """统一创建不同类型的模块"""

    @staticmethod
    def create_encoder(config, in_ch, out_ch) -> EncoderBlock
    @staticmethod
    def create_decoder(config, in_ch, out_ch) -> DecoderBlock
    @staticmethod
    def create_bottleneck(config, in_ch, out_ch) -> BottleneckBlock
    @staticmethod
    def create_skip(config, channels) -> SkipConnection
```

## 📦 配置驱动的模型创建

### 基础配置格式

```python
config = {
    'encoder_config': {'type': 'didc', ...},      # 编码器配置
    'bottleneck_config': {'type': 'tri_oriented_mamba', ...},  # 瓶颈层配置
    'skip_config': {'type': 'agfm', ...},         # 跳跃连接配置
    'decoder_config': {'type': 'didc', ...},      # 解码器配置
}

model = ModularUNet3D(**config)
```

### 支持的模块类型

#### 编码器/解码器
| 类型 | 说明 | 参数量 |
|------|------|--------|
| `standard` | 标准3D卷积 | 基准 |
| `didc` | DIDC轻量化 | -87% |

#### 瓶颈层
| 类型 | 说明 | 特点 |
|------|------|------|
| `standard` | 标准卷积 | 基准 |
| `bidirectional_mamba` | 双向Mamba | 前向+后向 |
| `tri_oriented_mamba` | 三向Mamba | D/H/W轴 |
| `drbd_mamba` | DRBD-Mamba | 6方向扫描 |

#### 跳跃连接
| 类型 | 说明 | 参数增加 |
|------|------|----------|
| `direct` | 直接拼接 | 0 |
| `agfm` | AGFM融合 | +1.33M |

## 🎯 预定义配置

### Stage1: DIDC Only
```python
create_stage1_model()
# 等价于:
ModularUNet3D(
    encoder_config={'type': 'didc'},
    bottleneck_config={'type': 'standard'},
    skip_config={'type': 'direct'},
    decoder_config={'type': 'didc'},
)
```
**参数量**: 1.09M

### Stage2: DIDC + BiMamba
```python
create_stage2_model()
# 等价于:
ModularUNet3D(
    encoder_config={'type': 'didc'},
    bottleneck_config={'type': 'bidirectional_mamba', 'd_state': 16},
    skip_config={'type': 'direct'},
    decoder_config={'type': 'didc'},
)
```
**参数量**: 2.87M

### Stage3: DIDC + TriOrientedMamba + AGFM
```python
create_stage3_model()
# 等价于:
ModularUNet3D(
    encoder_config={'type': 'didc'},
    bottleneck_config={'type': 'tri_oriented_mamba', 'd_state': 16},
    skip_config={'type': 'agfm'},
    decoder_config={'type': 'didc'},
)
```
**参数量**: 2.58M

### DRBD-3Dir: DIDC + DRBDMamba (3方向)
```python
create_drbd_model(num_directions=3)
# 等价于:
ModularUNet3D(
    encoder_config={'type': 'didc'},
    bottleneck_config={'type': 'drbd_mamba', 'num_directions': 3, 'd_state': 16},
    skip_config={'type': 'direct'},
    decoder_config={'type': 'didc'},
)
```
**参数量**: 3.56M

### DRBD-6Dir: DIDC + DRBDMamba (6方向)
```python
create_drbd_model(num_directions=6)
```
**参数量**: 4.85M

## 🔬 实验配置示例

### 示例1: 对比不同Mamba模块
```python
experiments = [
    {
        'name': 'BiMamba',
        'bottleneck_config': {'type': 'bidirectional_mamba'},
    },
    {
        'name': 'TriOriented',
        'bottleneck_config': {'type': 'tri_oriented_mamba'},
    },
    {
        'name': 'DRBD-3Dir',
        'bottleneck_config': {'type': 'drbd_mamba', 'num_directions': 3},
    },
    {
        'name': 'DRBD-6Dir',
        'bottleneck_config': {'type': 'drbd_mamba', 'num_directions': 6},
    },
]
```

### 示例2: 对比AGFM的作用
```python
experiments = [
    {
        'name': 'No-AGFM',
        'skip_config': {'type': 'direct'},
    },
    {
        'name': 'With-AGFM',
        'skip_config': {'type': 'agfm'},
    },
]
```

### 示例3: 完整消融实验
```python
experiments = [
    # Baseline
    {
        'name': 'Standard-UNet',
        'encoder_config': {'type': 'standard'},
        'bottleneck_config': {'type': 'standard'},
        'skip_config': {'type': 'direct'},
        'decoder_config': {'type': 'standard'},
    },
    # DIDC effect
    {
        'name': 'DIDC-Only',
        'encoder_config': {'type': 'didc'},
        'bottleneck_config': {'type': 'standard'},
        'skip_config': {'type': 'direct'},
        'decoder_config': {'type': 'didc'},
    },
    # Mamba effect
    {
        'name': 'DIDC+BiMamba',
        'encoder_config': {'type': 'didc'},
        'bottleneck_config': {'type': 'bidirectional_mamba'},
        'skip_config': {'type': 'direct'},
        'decoder_config': {'type': 'didc'},
    },
    # AGFM effect
    {
        'name': 'DIDC+TriOriented+AGFM',
        'encoder_config': {'type': 'didc'},
        'bottleneck_config': {'type': 'tri_oriented_mamba'},
        'skip_config': {'type': 'agfm'},
        'decoder_config': {'type': 'didc'},
    },
]
```

## 📊 模块组合矩阵

| Encoder | Bottleneck | Skip | Decoder | 参数量 | 配置名 |
|---------|------------|------|---------|--------|--------|
| DIDC | Standard | Direct | DIDC | 1.09M | Stage1 |
| DIDC | BiMamba | Direct | DIDC | 2.87M | Stage2 |
| DIDC | TriOriented | Direct | DIDC | ~2M | - |
| DIDC | TriOriented | AGFM | DIDC | 2.58M | Stage3 |
| DIDC | DRBD-3Dir | Direct | DIDC | 3.56M | DRBD-3 |
| DIDC | DRBD-6Dir | Direct | DIDC | 4.85M | DRBD-6 |
| Standard | Standard | Direct | Standard | ~22M | Baseline |

## 🚀 使用方法

### 方法1: 使用预定义函数
```python
from src.models.modular_unet3d import (
    create_stage1_model,
    create_stage2_model,
    create_stage3_model,
    create_drbd_model,
)

model = create_stage3_model()
```

### 方法2: 自定义配置
```python
from src.models.modular_unet3d import ModularUNet3D

model = ModularUNet3D(
    in_channels=4,
    out_channels=3,
    init_features=16,
    encoder_config={'type': 'didc'},
    bottleneck_config={
        'type': 'drbd_mamba',
        'num_directions': 3,
        'd_state': 16,
    },
    skip_config={'type': 'agfm'},
    decoder_config={'type': 'didc'},
)
```

### 方法3: 运行对比实验
```bash
# 运行所有预定义配置的对比
uv run python scripts/train_modular_comparison.py

# 结果保存到: experiments/results/modular_comparison.json
```

## 🎨 添加新模块

### 1. 实现模块类
```python
class MyCustomBottleneck(BottleneckBlock):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        # 你的实现
        ...

    def forward(self, x):
        # 前向传播
        return x
```

### 2. 注册到工厂
```python
class ModuleFactory:
    @staticmethod
    def create_bottleneck(config, in_channels, out_channels):
        bn_type = config.get('type')

        if bn_type == 'my_custom':
            return MyCustomBottleneck(in_channels, out_channels, **config)
        # ... 其他类型
```

### 3. 使用新模块
```python
model = ModularUNet3D(
    bottleneck_config={'type': 'my_custom', 'param1': value1},
)
```

## ✅ 优势总结

1. **完全解耦**: 每个模块独立实现，互不影响
2. **灵活组合**: 通过配置任意组合不同模块
3. **易于扩展**: 添加新模块无需修改现有代码
4. **统一接口**: 所有模块共享相同的抽象接口
5. **并行实验**: 支持同时运行多个配置对比
6. **可复现性**: 配置即代码，易于复现

## 📁 文件结构

```
src/models/
├── modular_unet3d.py          # 统一模块化框架
├── didc.py                    # DIDC模块实现
├── mamba.py                   # BidirectionalMamba实现
├── tri_oriented_mamba.py      # TriOrientedMamba实现
├── drbd_mamba.py              # DRBDMamba实现
├── agfm.py                    # AGFM实现
└── ...

scripts/
└── train_modular_comparison.py # 统一实验对比脚本
```
