# CCEXP 代码模块报告

**项目**: 基于动态数据增强的MRI脑肿瘤分割模型研究  
**代码库**: `/Users/shaw/aboutPaper/ccexp/`  
**生成日期**: 2026年1月20日  
**作者**: 任帅帅 (湖北大学计算机学院)

---

## 1. 项目整体架构概览

### 1.1 目录结构

```
ccexp/
├── src/                          # 核心源代码
│   ├── models/                   # 模型架构 (14个模块)
│   │   ├── __init__.py          # 模块导出
│   │   ├── unet3d.py            # 基线3D U-Net
│   │   ├── didc.py              # DIDC轻量化模块
│   │   ├── mamba.py             # 纯PyTorch Mamba实现
│   │   ├── tri_oriented_mamba.py # 三向扫描Mamba
│   │   ├── umamba_bottleneck.py # U-Mamba瓶颈层
│   │   ├── agfm.py              # 自适应门控融合模块
│   │   ├── lmamba_net.py        # Stage 1: DIDC-UNet
│   │   ├── lmambanet_stage2.py  # Stage 2: DIDC + Mamba
│   │   ├── lmambanet_stage3.py  # Stage 3: ToM + AGFM
│   │   ├── adaptive_mamba.py    # 自适应Mamba变体
│   │   ├── adaptive_umamba.py   # 自适应U-Mamba
│   │   ├── baseline_monai.py    # MONAI SegResNet基线
│   │   └── drbd_mamba.py        # DRBD-Mamba参考实现
│   ├── data/                     # 数据加载
│   ├── training/                 # 训练逻辑
│   │   ├── trainer.py           # PyTorch Lightning训练器
│   │   └── losses.py            # 损失函数
│   ├── metrics/                  # 评估指标
│   │   └── dice.py              # Dice系数计算
│   └── utils/                    # 工具函数
│       ├── visualization.py     # 预测可视化
│       └── checkpoint.py        # 模型保存
├── scripts/                      # 训练/评估脚本
├── experiments/                  # 实验配置和结果
├── tests/                        # 单元测试
└── docs/                         # 文档
```

### 1.2 模型架构层次

```
                    ┌─────────────────────────────────────┐
                    │           完整模型层                 │
                    │  LMambaNet_Stage1/2/3, UNet3D      │
                    └───────────────┬─────────────────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              │                     │                     │
   ┌──────────┴──────────┐ ┌───────┴───────┐ ┌──────────┴──────────┐
   │   编码器/解码器块     │ │   瓶颈层       │ │   跳跃连接融合       │
   │  LEncoderBlock      │ │  UMamba       │ │      AGFM          │
   │  LDecoderBlock      │ │  TriOriented  │ │                    │
   └──────────┬──────────┘ └───────┬───────┘ └──────────┬──────────┘
              │                     │                     │
   ┌──────────┴──────────┐ ┌───────┴───────┐ ┌──────────┴──────────┐
   │      基础模块        │ │   Mamba模块   │ │   融合模块          │
   │   DIDCModule        │ │  MambaBlock   │ │  Gate Conv         │
   │   DepthwiseSepConv  │ │  SelectiveSSM │ │  Sigmoid           │
   └─────────────────────┘ └───────────────┘ └─────────────────────┘
```

---

## 2. 各模块功能说明和参数量统计

### 2.1 参数量汇总表

| 模型 | 参数量 | 相比Baseline | 说明 |
|------|--------|--------------|------|
| **UNet3D (Baseline)** | 22.58M | - | 标准3D U-Net |
| **MONAI SegResNet** | 1.06M | ↓95.3% | MONAI官方轻量基线 |
| **Stage 1 (DIDC only)** | 2.97M | ↓86.8% | DIDC替换所有DoubleConv |
| **Stage 2 (+BiMamba)** | 3.49M | ↓84.5% | 添加Mamba瓶颈层 |
| **Stage 3 (no AGFM)** | 3.06M | ↓86.4% | 使用TriOrientedMamba |
| **Stage 3 (+AGFM)** | 4.02M | ↓82.2% | 完整架构 |

> **轻量化目标**: < 3.5M 参数  
> **达成状态**: Stage 1-3 (no AGFM) 均满足, Stage 3 (+AGFM) 略超

### 2.2 基础模块

#### 2.2.1 DepthwiseSeparableConv3d (`didc.py`)

**功能**: 3D深度可分离卷积，大幅减少参数量

**架构**:
```
Input (C_in)
    ↓
Depthwise Conv3d (groups=C_in)  # 每通道独立处理
    ↓
Pointwise Conv3d (1x1x1)        # 通道融合
    ↓
BatchNorm3d + ReLU
    ↓
Output (C_out)
```

**参数量对比** (k=3, C_in=C_out=64):
- 标准卷积: 9 × 64 × 64 = 36,864
- 3D-DSC: 9 × 64 + 64 × 64 = 4,672 (**减少87.3%**)

#### 2.2.2 DIDCModule (`didc.py`)

**功能**: 空洞Inception深度可分离卷积模块，融合多尺度特征

**架构**:
```
Input (C_in)
    ↓
1x1x1 Conv (降维到 C_in/2)
    ↓
┌───────┬───────┬───────┬───────┐
│ 1x1x1 │ 3x3x3 │ 3x3x3 │ 5x5x5 │
│ Conv  │ dil=1 │ dil=2 │ dil=2 │
│       │ 3D-DSC│ 3D-DSC│ 3D-DSC│
└───────┴───────┴───────┴───────┘
    ↓ Concatenate
1x1x1 Conv (融合到 C_out)
    ↓
Output (C_out)
```

**设计思想**:
- 来自 **LIU-Net** 的多核Inception并行结构
- 来自 **LightSegMamba** 的空洞卷积多尺度感受野
- 来自 **BTIS-Net** 的3D深度可分离卷积轻量化

**感受野**: 1×1, 3×3, 5×5 (空洞), 9×9 (空洞)

---

### 2.3 Mamba模块

#### 2.3.1 SelectiveSSM (`mamba.py`)

**功能**: 选择性状态空间模型 (S6) - Mamba的核心组件

**纯PyTorch实现**, 无需CUDA编译，支持Mac/GPU

**架构**:
```python
def forward(x):  # (B, L, D)
    # 输入投影并分为两个分支
    x, z = self.in_proj(x).chunk(2)
    
    # 1D卷积
    x = conv1d(x)
    x = silu(x)
    
    # 选择性SSM递归计算
    y = self._ssm(x)
    
    # 门控
    y = y * silu(z)
    
    # 输出投影
    return self.out_proj(y)
```

**关键参数**:
- `d_model`: 模型维度
- `d_state`: 状态维度 (默认16)
- `d_conv`: 卷积核大小 (默认4)
- `expand`: 扩展因子 (默认2)

#### 2.3.2 BidirectionalMamba (`mamba.py`)

**功能**: 双向Mamba模块，捕获全局上下文

```python
def forward(x):  # (B, L, D)
    # 前向
    forward_out = self.forward_mamba(x)
    
    # 后向 (翻转序列)
    backward_out = self.backward_mamba(flip(x))
    backward_out = flip(backward_out)
    
    # 融合
    return (forward_out + backward_out) / 2
```

#### 2.3.3 TriOrientedMamba (`tri_oriented_mamba.py`)

**功能**: 三向扫描Mamba模块，从三个方向捕获3D体积的全局依赖

**核心思想**:
```
D轴扫描: 层面间关系 (D, H, W) -> flatten D
H轴扫描: 垂直方向 (H, D, W) -> flatten H  
W轴扫描: 水平方向 (W, H, D) -> flatten W
```

**自适应Fallback**:
```python
if mamba_ssm_available:
    # CUDA版本 - 使用官方mamba_ssm库
    out = mamba_d(x) + mamba_h(x) + mamba_w(x)
else:
    # Mac Fallback - 使用非对称卷积模拟
    # 分支1: 3x3x3 标准卷积 (D轴主导)
    # 分支2: 1x3x1 卷积 (H轴强调)
    # 分支3: 1x1x3 卷积 (W轴强调)
    out = fusion(cat([conv_d(x), conv_h(x), conv_w(x)]))
```

**参考论文**: SegMamba (arXiv:2401.13560)

---

### 2.4 瓶颈层模块

#### 2.4.1 UMambaBottleneck (`umamba_bottleneck.py`)

**功能**: 在U-Net瓶颈层集成Mamba进行全局上下文建模

**架构**:
```
3D Input (B, C, D, H, W)
    ↓
in_proj: 1x1x1 Conv + BN + ReLU
    ↓
Reshape: (B, C, D*H*W) -> (B, L, C)
    ↓
BidirectionalMamba × N layers
    ↓
Reshape: (B, L, C) -> (B, C, D, H, W)
    ↓
Residual + out_proj
    ↓
3D Output (B, C_out, D, H, W)
```

#### 2.4.2 EfficientUMambaBottleneck (`umamba_bottleneck.py`)

**功能**: 高效版瓶颈层，适用于Mac/低内存环境

**优化**:
- 单向Mamba (减少内存)
- 单层Mamba (减少计算)
- 更小的状态维度 (d_state=8)

---

### 2.5 融合模块

#### 2.5.1 AGFM (`agfm.py`)

**功能**: 自适应门控融合模块，融合CNN局部特征和Mamba全局特征

**架构**:
```
         Input x
            │
    ┌───────┴───────┐
    │               │
┌───┴───┐       ┌───┴───┐
│  CNN  │       │ Mamba │
│Branch │       │Branch │
│(DIDC) │       │(ToM)  │
└───┬───┘       └───┬───┘
    │               │
local_feat    global_feat
    │               │
    └───────┬───────┘
            │
    ┌───────┴───────┐
    │     Gate      │
    │ σ(conv([l,g]))│
    └───────┬───────┘
            │
    gate×local + (1-gate)×global
            │
         Output
```

**设计思想**:
- **CNN分支**: 使用DIDCModule捕获多尺度局部特征
- **Mamba分支**: 使用TriOrientedMamba捕获全局上下文
- **门控机制**: 自适应学习融合权重

---

## 3. 模型演进路线 (Stage 1→2→3)

### 3.1 Stage 1: DIDC-UNet (`lmamba_net.py`)

**目标**: 验证DIDC模块的轻量化效果

**改进点**:
- 用DIDCModule替换所有DoubleConv3D
- 保持U-Net基本架构不变
- 瓶颈层暂用DIDC

**参数量**: 2.97M (减少86.8%)

```python
class LMambaNet_Stage1(nn.Module):
    def __init__(self):
        # 编码器: 4层LEncoderBlock (DIDC + Pool)
        self.enc1 = LEncoderBlock(4, 32)
        self.enc2 = LEncoderBlock(32, 64)
        self.enc3 = LEncoderBlock(64, 128)
        self.enc4 = LEncoderBlock(128, 256)
        
        # 瓶颈层: DIDC (暂时)
        self.bottleneck = DIDCModule(256, 512)
        
        # 解码器: 4层LDecoderBlock (Up + Skip + DIDC)
        self.dec4 = LDecoderBlock(512, 256, 256)
        ...
```

### 3.2 Stage 2: DIDC + Mamba瓶颈 (`lmambanet_stage2.py`)

**目标**: 引入Mamba进行全局上下文建模

**改进点**:
- 瓶颈层替换为EfficientUMambaBottleneck
- 保持编码器/解码器使用DIDC

**参数量**: 3.49M (增加0.52M用于Mamba)

```python
class LMambaNet_Stage2(nn.Module):
    def __init__(self):
        # 编码器: 复用Stage1
        ...
        
        # 瓶颈层: Mamba ⭐ NEW
        self.bottleneck = EfficientUMambaBottleneck(
            in_channels=256,
            out_channels=512,
            d_state=8,
        )
        
        # 解码器: 复用Stage1
        ...
```

### 3.3 Stage 3: ToM + AGFM (`lmambanet_stage3.py`)

**目标**: 完整混合架构，最大化CNN-Mamba协同效果

**改进点**:
1. 瓶颈层使用TriOrientedMamba (三向扫描)
2. 跳跃连接使用AGFM (自适应融合)

**参数量**: 
- 无AGFM: 3.06M
- 有AGFM: 4.02M

```python
class LMambaNet_Stage3(nn.Module):
    def __init__(self, use_agfm=True):
        # 编码器
        ...
        
        # 瓶颈层: TriOrientedMamba ⭐ NEW
        self.bottleneck = nn.Sequential(
            DIDCModule(256, 256),
            TriOrientedMamba(256, d_state=16),
        )
        
        # AGFM模块 (可选) ⭐ NEW
        if use_agfm:
            self.agfm4 = AGFM(256)
            self.agfm3 = AGFM(128)
            self.agfm2 = AGFM(64)
            self.agfm1 = AGFM(32)
        
        # 解码器
        ...
    
    def forward(self, x):
        # 编码
        enc1_down, enc1_skip = self.enc1(x)
        ...
        
        # 瓶颈
        bottleneck = self.bottleneck(enc4_down)
        
        # 处理Skip连接 (应用AGFM)
        if self.use_agfm:
            skip4 = self.agfm4(enc4_skip)
            skip3 = self.agfm3(enc3_skip)
            ...
        
        # 解码
        dec4 = self.dec4(bottleneck, skip4)
        ...
```

### 3.4 演进对比图

```
┌────────────────────────────────────────────────────────────────────┐
│                        模型演进路线图                               │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│  Baseline (22.6M)                                                  │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │ DoubleConv │ DoubleConv │ DoubleConv │ DoubleConv │         │  │
│  │    Enc1    │    Enc2    │   Bottleneck│    Dec    │ Final   │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                              ↓                                     │
│  Stage 1 (2.97M) - 减少86.8%                                       │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │   DIDC     │    DIDC    │    DIDC     │   DIDC    │         │  │
│  │   Enc1     │    Enc2    │  Bottleneck │    Dec    │ Final   │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                              ↓                                     │
│  Stage 2 (3.49M)                                                   │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │   DIDC     │    DIDC    │  ⭐Mamba⭐  │   DIDC    │         │  │
│  │   Enc1     │    Enc2    │  Bottleneck │    Dec    │ Final   │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                              ↓                                     │
│  Stage 3 (4.02M)                                                   │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │   DIDC     │    DIDC    │ ⭐ToM⭐     │   DIDC    │         │  │
│  │   Enc1     │    Enc2    │  Bottleneck │    Dec    │ Final   │  │
│  │     │           │           │             │                 │  │
│  │   AGFM       AGFM        AGFM          AGFM                │  │
│  │   Skip1      Skip2       Skip3         Skip4                │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
```

---

## 4. 核心创新点技术实现分析

### 4.1 创新点一: DIDC轻量化模块

**技术实现**:

```python
class DIDCModule(nn.Module):
    def __init__(self, in_channels, out_channels, reduction_ratio=2):
        # 1. 降维 (减少计算量)
        reduced = in_channels // reduction_ratio
        self.preliminary_conv = nn.Conv3d(in_channels, reduced, 1)
        
        # 2. 多分支并行处理
        self.branch1 = nn.Conv3d(reduced, reduced, 1)              # 1x1
        self.branch2 = DepthwiseSeparableConv3d(reduced, reduced, 3, dil=1)  # 3x3
        self.branch3 = DepthwiseSeparableConv3d(reduced, reduced, 3, dil=2)  # 5x5
        self.branch4 = DepthwiseSeparableConv3d(reduced, reduced, 5, dil=2)  # 9x9
        
        # 3. 特征融合
        self.fusion = nn.Conv3d(reduced * 4, out_channels, 1)
```

**参数量分析**:
- 标准DoubleConv3D (32→64): ~56K参数
- DIDC模块 (32→64): ~14K参数
- **减少约75%**

### 4.2 创新点二: TriOrientedMamba三向扫描

**技术实现**:

```python
class TriOrientedMamba(nn.Module):
    def forward(self, x):  # (B, C, D, H, W)
        B, C, D, H, W = x.shape
        
        # 方向1: D轴扫描
        x1 = x.flatten(2).transpose(1, 2)  # (B, D*H*W, C)
        out1 = self.mamba_d(x1).view(B, C, D, H, W)
        
        # 方向2: H轴扫描
        x2 = x.permute(0, 1, 3, 2, 4).flatten(2).transpose(1, 2)
        out2 = self.mamba_h(x2).view(B, C, H, D, W).permute(0, 1, 3, 2, 4)
        
        # 方向3: W轴扫描
        x3 = x.permute(0, 1, 4, 3, 2).flatten(2).transpose(1, 2)
        out3 = self.mamba_w(x3).view(B, C, W, H, D).permute(0, 1, 4, 3, 2)
        
        # 求和融合
        return out1 + out2 + out3
```

**优势**:
- 比单向Mamba捕获更全面的空间依赖
- 比双向Mamba更适合3D医学图像

### 4.3 创新点三: AGFM自适应门控融合

**技术实现**:

```python
class AGFM(nn.Module):
    def forward(self, x):
        # CNN分支: 局部多尺度特征
        local_feat = self.cnn_branch(x)  # DIDCModule
        
        # Mamba分支: 全局上下文特征
        global_feat = self.mamba_branch(x)  # TriOrientedMamba
        
        # 门控融合
        combined = torch.cat([local_feat, global_feat], dim=1)
        gate = self.sigmoid(self.gate_conv(combined))
        
        # 自适应加权
        out = gate * local_feat + (1 - gate) * global_feat
        return out
```

**设计理念**:
- 局部特征擅长边界精确定位
- 全局特征擅长语义一致性
- 自适应学习最优融合权重

---

## 5. 与开题报告设计的对应关系

### 5.1 对应表

| 开题报告设计 | 代码实现 | 文件位置 |
|-------------|---------|---------|
| **工作一**: L-MambaNet轻量化架构 | LMambaNet_Stage1/2/3 | `lmamba_net.py`, `lmambanet_stage2.py`, `lmambanet_stage3.py` |
| 空洞Inception卷积 | DIDCModule | `didc.py` (lines 80-180) |
| 深度可分离卷积 | DepthwiseSeparableConv3d | `didc.py` (lines 20-77) |
| Mamba瓶颈层 | UMambaBottleneck, TriOrientedMamba | `umamba_bottleneck.py`, `tri_oriented_mamba.py` |
| **工作二**: AGFM融合模块 | AGFM | `agfm.py` (lines 22-89) |
| CNN局部特征提取 | DIDCModule in AGFM | `agfm.py` (line 59) |
| Mamba全局特征提取 | TriOrientedMamba in AGFM | `agfm.py` (line 62) |
| 门控融合机制 | gate_conv + sigmoid | `agfm.py` (lines 65-66, 83-87) |
| **工作三**: 数据增强 | (待实现) | - |
| **评估指标** | DiceMetrics | `dice.py` (lines 14-116) |
| Dice Loss | dice_loss | `losses.py` (lines 8-51) |
| Combined Loss | combined_loss | `losses.py` (lines 82-103) |

### 5.2 实现进度

| 模块 | 设计 | 实现 | 测试 | 状态 |
|------|------|------|------|------|
| DIDC模块 | ✅ | ✅ | ✅ | 完成 |
| 3D深度可分离卷积 | ✅ | ✅ | ✅ | 完成 |
| Mamba基础模块 | ✅ | ✅ | ✅ | 完成 |
| TriOrientedMamba | ✅ | ✅ | ✅ | 完成 |
| UMamba瓶颈层 | ✅ | ✅ | ✅ | 完成 |
| AGFM融合模块 | ✅ | ✅ | ✅ | 完成 |
| LMambaNet Stage1 | ✅ | ✅ | ✅ | 完成 |
| LMambaNet Stage2 | ✅ | ✅ | ✅ | 完成 |
| LMambaNet Stage3 | ✅ | ✅ | ✅ | 完成 |
| GliGAN数据增强 | ✅ | ❌ | ❌ | 未开始 |
| On-the-fly增强 | ✅ | ❌ | ❌ | 未开始 |

---

## 6. 代码质量评估和改进建议

### 6.1 代码质量评估

#### 优点

1. **模块化设计**: 每个功能独立成模块，便于测试和复用
2. **完整的文档**: 每个模块都有详细的中英文注释
3. **渐进式架构**: Stage 1→2→3 逐步引入创新点
4. **Mac兼容**: 所有Mamba模块都有卷积Fallback
5. **自测试代码**: 每个模块文件都包含 `if __name__ == "__main__"` 测试

#### 需要改进的方面

| 问题 | 严重程度 | 改进建议 |
|------|----------|---------|
| 缺少数据加载器实现 | 高 | 实现BraTS2023 Dataset类 |
| 缺少数据增强模块 | 高 | 实现On-the-fly增强策略 |
| Mamba递归实现效率低 | 中 | 考虑使用并行scan算法 |
| 缺少HD95指标 | 中 | 添加Hausdorff距离计算 |
| 缺少学习率调度器完整实现 | 低 | 在trainer中完善scheduler配置 |

### 6.2 具体改进建议

#### 6.2.1 Mamba效率优化

当前的递归实现时间复杂度为O(L):

```python
# 当前: 逐时间步递归
for i in range(L):
    h = (1 - dA) * h + dB * x_t
```

建议实现并行scan (时间复杂度O(log L)):

```python
# 优化: 使用并行前缀和
def parallel_scan(A, B, x):
    # 使用PyTorch的scan操作或自定义CUDA kernel
    return associative_scan(combine_fn, (A, B, x))
```

#### 6.2.2 添加数据增强模块

```python
# 建议添加: src/data/augmentation.py
class OnTheFlyAugmentation:
    """靶向性即时数据增强"""
    
    def __init__(self, p_spatial=0.5, p_intensity=0.3):
        self.spatial_transforms = [
            RandomFlip3D(),
            RandomRotate3D(),
            RandomScale3D(),
        ]
        self.intensity_transforms = [
            RandomBrightnessContrast(),
            RandomGaussianNoise(),
        ]
    
    def __call__(self, image, label):
        # 根据肿瘤区域自适应增强
        tumor_mask = label > 0
        if tumor_mask.sum() < threshold:
            # 小肿瘤: 增加空间变换概率
            ...
```

#### 6.2.3 添加HD95指标

```python
# 建议添加到: src/metrics/hausdorff.py
def hausdorff_distance_95(pred, target):
    """计算95th百分位Hausdorff距离"""
    from scipy.ndimage import distance_transform_edt
    
    pred_boundary = get_boundary(pred)
    target_boundary = get_boundary(target)
    
    distances = distance_transform_edt(~pred_boundary)[target_boundary]
    return np.percentile(distances, 95)
```

### 6.3 测试覆盖建议

```
tests/
├── unit/
│   ├── test_didc.py        # ✅ 已有
│   ├── test_mamba.py       # 建议添加
│   ├── test_agfm.py        # 建议添加
│   └── test_lmambanet.py   # 建议添加
├── integration/
│   ├── test_training.py    # 建议添加
│   └── test_inference.py   # 建议添加
└── benchmark/
    ├── test_speed.py       # 建议添加
    └── test_memory.py      # 建议添加
```

---

## 7. 附录

### 7.1 模块依赖关系

```mermaid
graph TD
    A[unet3d.py] --> B[DoubleConv3D]
    
    C[didc.py] --> D[DepthwiseSeparableConv3d]
    C --> E[DIDCModule]
    
    F[mamba.py] --> G[SelectiveSSM]
    F --> H[MambaBlock]
    F --> I[BidirectionalMamba]
    
    J[tri_oriented_mamba.py] --> K[TriOrientedMamba]
    K -.-> |fallback| D
    K -.-> |CUDA| G
    
    L[umamba_bottleneck.py] --> M[UMambaBottleneck]
    L --> N[EfficientUMambaBottleneck]
    M --> I
    N --> H
    
    O[agfm.py] --> P[AGFM]
    P --> E
    P --> K
    
    Q[lmamba_net.py] --> R[LMambaNet_Stage1]
    R --> E
    
    S[lmambanet_stage2.py] --> T[LMambaNet_Stage2]
    T --> E
    T --> N
    
    U[lmambanet_stage3.py] --> V[LMambaNet_Stage3]
    V --> E
    V --> K
    V --> P
```

### 7.2 参考论文

| 论文 | 借鉴点 | 代码位置 |
|------|--------|---------|
| LIU-Net (2021) | 多核Inception并行结构 | `didc.py` |
| LightSegMamba (2024) | DASPP空洞卷积 | `didc.py` |
| BTIS-Net | 3D深度可分离卷积 | `didc.py` |
| Mamba (2023) | 选择性状态空间模型 | `mamba.py` |
| SegMamba (2024) | 三向扫描策略 | `tri_oriented_mamba.py` |
| U-Mamba (2024) | U-Net + Mamba瓶颈 | `umamba_bottleneck.py` |

---

**报告结束**

*本报告基于代码库 `/Users/shaw/aboutPaper/ccexp/` 自动生成*
