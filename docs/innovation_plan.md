# 论文创新点实现计划

## 创新点概览

### 工作1: DIDC模块 (Dilated Inception Depthwise Convolution)
**目标**: 轻量化编码器/解码器，将参数量从22.6M降至<3.5M

**核心思想**:
```
LIU-Net多核并行 + LightSegMamba多空洞并行 + BTIS-Net 3D-DSC
        ↓                    ↓                      ↓
   3x3和5x5核并行      dilation=1,2并行      深度可分离卷积
        ↓                    ↓                      ↓
                    我们的DIDC模块
```

**设计**:
- 1x1x1 标准卷积（降维）
- 3x3x3 3D-DSC (dilation=1)
- 3x3x3 3D-DSC (dilation=2)
- 5x5x5 3D-DSC (dilation=1)
- 5x5x5 3D-DSC (dilation=2)
- Concatenate + 1x1x1卷积融合

---

### 工作2: Mamba瓶颈层
**目标**: 用U-Mamba模块替换标准瓶颈层，线性复杂度建模全局上下文

**设计**:
- 参考: IDC-MambaUNet, SegMamba
- 替换位置: U-Net最底层的瓶颈层
- 组件: 双向Mamba扫描 + 残差连接

---

### 工作3: AGFM模块 (Adaptive Gated Fusion)
**目标**: 自适应融合全局(Mamba)和局部(CNN)特征的智能跳跃连接

**设计**:
```
编码器特征
    ↓
┌───┴───┐
│       │
Mamba   CNN  ← 并行分支
分支    分支
│       │
└───┬───┘
    ↓
门控融合  ← 自适应权重
    ↓
解码器
```

---

## 实现顺序

### 阶段1: DIDC模块 (优先)
原因:
- 不依赖外部库(mamba-ssm)
- 可立即看到参数量降低效果
- 为后续工作打好基础

任务:
- [ ] 1.1 实现3D深度可分离卷积(3D-DSC)
- [ ] 1.2 实现空洞Inception模块
- [ ] 1.3 替换DoubleConv3D为DIDC模块
- [ ] 1.4 训练验证轻量化效果

### 阶段2: Mamba瓶颈层
依赖: 需要安装mamba-ssm库

任务:
- [ ] 2.1 安装mamba-ssm
- [ ] 2.2 实现双向Mamba扫描
- [ ] 2.3 实现U-Mamba瓶颈层
- [ ] 2.4 集成到U-Net并测试

### 阶段3: AGFM模块
依赖: 需要Mamba和CNN分支

任务:
- [ ] 3.1 设计Mamba分支(复用ToM模块)
- [ ] 3.2 设计CNN分支(复用DIDC)
- [ ] 3.3 实现门控融合机制
- [ ] 3.4 集成到U-Net跳跃连接
- [ ] 3.5 端到端训练验证

---

## 技术栈

### 核心依赖
```python
torch>=2.0.0
mamba-ssm>=1.0.0  # Mamba实现
einops           # 张量操作
```

### 参考文献
1. LIU-Net: 多核Inception并行
2. LightSegMamba: ToM模块 + DASPP模块
3. BTIS-Net: 3D深度可分离卷积
4. IDC-MambaUNet: U-Mamba瓶颈层
5. SegMamba: Mamba架构参考

---

## 性能目标

| 指标 | Baseline | DIDC | +Mamba | +AGFM |
|------|----------|------|--------|-------|
| 参数量 | 22.6M | <5M | ~5M | ~6M |
| Dice WT | 0.62 | ~0.60 | ~0.65 | >0.70 |
| Dice TC | 0.11 | ~0.10 | ~0.15 | >0.20 |
| Dice ET | 0.01 | ~0.01 | ~0.02 | >0.05 |

**最终目标**: 参数量 < 3.5M，Dice WT > 0.90

---

## 实现路线图

```
Week 1: DIDC模块
├── Day 1-2: 3D-DSC实现
├── Day 3-4: DIDC模块设计
└── Day 5-7: 集成与测试

Week 2: Mamba瓶颈
├── Day 1-2: mamba-ssm集成
├── Day 3-4: U-Mamba实现
└── Day 5-7: 集成与测试

Week 3: AGFM模块
├── Day 1-2: 双分支设计
├── Day 3-4: 门控融合实现
└── Day 5-7: 集成与测试

Week 4: 完整训练
├── 完整模型训练
├── 性能对比分析
└── 论文实验数据整理
```
