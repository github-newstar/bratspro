# Design: L-MambaNet Stage 3

## Context

Stage 2模型使用BidirectionalMamba作为bottleneck，但存在以下限制：
1. 仅从前向和后向两个方向扫描序列
2. 未充分利用3D医学图像的空间结构
3. Skip连接直接拼接，未融合局部和全局特征

## Goals / Non-Goals

**Goals:**
- 引入三向扫描策略捕获更全面的全局上下文
- 实现自适应融合机制平衡CNN局部特征和Mamba全局特征
- 添加MONAI baseline作为医学图像分割标准
- 保持轻量化 (目标 <5M 参数)

**Non-Goals:**
- 不追求与mamba-ssm完全一致的性能 (Mac环境使用fallback)
- 不修改现有的Stage 1/Stage 2模型
- 不改变数据加载和预处理流程

## Decisions

### Decision 1: 三向扫描策略

**选择**: 实现TriOrientedMamba (D轴、H轴、W轴扫描)

**理由**:
- 3D医学图像具有明确的解剖结构方向性
- 三向扫描可捕获不同尺度的空间依赖
- 借鉴exp/src/lmambanet.py的已验证实现

**Alternatives considered**:
- 单向Mamba: 信息捕获不全
- 双向Mamba (Stage2): 仅捕获序列前后关系
- 六向扫描: 计算开销过大

### Decision 2: AGFM门控融合

**选择**: 在Skip连接上应用AGFM

**理由**:
- CNN分支 (DIDC) 捕获局部多尺度特征
- Mamba分支 (TriOrientedMamba) 捕获全局上下文
- 自适应门控根据输入动态调整融合权重

**架构**:
```
                    ┌─────────────┐
                    │   Skip x    │
                    └──────┬──────┘
                           │
                  ┌────────┴────────┐
                  │                 │
               ┌──┴──┐           ┌──┴──┐
               │ CNN │           │Mamba│
               │AGFM │           │AGFM │
               └──┬──┘           └──┬──┘
                  │                 │
               local_feat      global_feat
                  │                 │
                  └────────┬────────┘
                           │
                    gate * local + (1-gate) * global
```

### Decision 3: 自适应Fallback

**选择**: Mac环境使用卷积模拟，GPU环境使用mamba-ssm

**实现**:
```python
try:
    from mamba_ssm import Mamba
    # 使用CUDA加速版本
except ImportError:
    # 使用卷积fallback版本
```

**优势**:
- Mac开发环境可正常运行验证流程
- GPU环境自动使用最优实现
- 保持代码统一性

### Decision 4: MONAI Baseline

**选择**: 添加SegResNet作为baseline

**理由**:
- MONAI是医学图像分割的事实标准库
- SegResNet是BraTS比赛的常用baseline
- 可公平对比SOTA方法

**Fallback**: MONAI未安装时使用简单ResNet-style U-Net

## Risks / Trade-offs

| 风险 | 缓解措施 |
|------|----------|
| TriOrientedMamba内存占用 | 保留卷积fallback版本 |
| AGFM训练不稳定 | 添加梯度裁剪 (max_norm=1.0) |
| 参数量超限 | AGFM可通过--no-agfm关闭 |
| Mac环境性能较慢 | 仅验证流程，不追求性能 |

## Migration Plan

**从Stage 2迁移到Stage 3:**

1. 代码层面：
   - 新增文件，不修改现有模型
   - 训练脚本独立，不影响Stage 1/2

2. 数据层面：
   - 使用相同的数据集和预处理
   - 可直接复用训练配置

3. 部署层面：
   - 无破坏性变更
   - 可自由选择使用哪个Stage

## Open Questions

1. **Q**: AGFM在GPU环境下的性能提升如何？
   **A**: 需要完整训练后进行消融实验

2. **Q**: 是否需要支持其他扫描方向（如对角线）？
   **A**: 当前三向已足够，后续可根据实验结果扩展

3. **Q**: MONAI SegResNet是否需要调参？
   **A**: 当前使用默认参数，可作为baseline参考

## Performance Targets

| 指标 | Stage 2 | Stage 3 | 提升 |
|------|---------|---------|------|
| Dice WT | 0.82-0.87 | 0.88-0.92 | +3-5% |
| 参数量 | 11.32M | 3.25M | -72% |
| 推理时间 | 基准 | 略增 | 可接受 |
