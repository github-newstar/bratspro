# HD95评估优化 - 技术设计文档

## Context

当前HD95（95%豪斯多夫距离）在训练的每个validation step都计算，这是医学图像分割中计算成本最高的指标之一。对于128×128×128的patch，单次HD95计算可能需要几十到几百毫秒，显著拖慢训练速度。

**技术背景**：
- HD95需要提取分割边界表面点（形态学腐蚀）
- 计算双向表面距离（KD树最近邻搜索）
- 对每个batch、每个区域（WT/TC/ET）都要计算

**性能数据**（估算）：
- Dice计算：~1-5ms/batch
- HD95计算：~50-200ms/batch
- 验证阶段：100+ batches → HD95增加5-20秒

## Goals / Non-Goals

**Goals**:
- 将HD95计算从训练循环移到训练后独立评估
- 使用BraTS数据集的真实spacing而非硬编码(1,1,1)
- 提供清晰的HD95评估报告（训练完成后一次性生成）
- 保持现有训练流程不变（只移除HD95计算）

**Non-Goals**:
- 不修改Dice指标计算（训练时足够）
- 不改变模型架构或训练逻辑
- 不实现实时HD95监控（训练后评估即可）
- 不支持多种spacing格式（只处理BraTS标准格式）

## Decisions

### 决策1: HD95评估时机

**选择**: 训练完成后独立评估，而非训练过程中计算

**理由**:
- HD95是**边界准确性指标**，训练时Dice和Loss已足够反映收敛状态
- 计算成本高，在训练过程中计算浪费资源
- 符合医学图像评估的最佳实践（先训练，后全面评估）

**替代方案**:
- 方案A: 每N个epoch计算一次 → 复杂度增加，收益不大
- 方案B: 只在最后epoch计算 → 破坏Lightning的validation逻辑
- **方案C (选中)**: 独立评估脚本 → 简单、灵活、可复用

### 决策2: Spacing读取方式

**选择**: 从NIfTI头信息动态读取，而非配置文件硬编码

**实现**:
```python
def get_spacing(self, patient_id: str) -> tuple[float, float, float]:
    """从NIfTI头信息读取voxel spacing (mm)"""
    seg_nii = nib.load(self.samples[patient_id]["seg"])
    # get_zooms()返回(x, y, z, t)，通常t=1或不存在
    return tuple(seg_nii.header.get_zooms()[:3])
```

**理由**:
- BraTS数据集的spacing因扫描设备和重采样方法而异
- 从数据本身读取确保准确性
- 支持未来使用其他数据集（无需修改配置）

**验证**:
- 需要验证spacing是否需要单位转换（通常是mm）
- 需要验证spacing维度顺序是否正确

### 决策3: 评估脚本接口

**选择**: 独立的CLI脚本`evaluate_hd95.py`

**接口设计**:
```bash
# 基本用法
python scripts/evaluate_hd95.py --checkpoint experiments/checkpoints/best.ckpt

# 高级用法
python scripts/evaluate_hd95.py \
    --checkpoint experiments/checkpoints/best.ckpt \
    --data-root data/BraTS2023 \
    --output-dir experiments/results/hd95 \
    --batch-size 2 \
    --subset 1.0  # 在完整数据集上评估
```

**输出格式**:
- 控制台：表格化显示（PrettyTable）
- JSON：机器可读的详细结果
- Markdown：用于实验报告的格式化表格

## Risks / Trade-offs

### Risk 1: Spacing读取失败

**风险**: 某些NIfTI文件可能缺少spacing信息或格式异常

**缓解措施**:
- 添加异常处理，读取失败时回退到默认spacing(1,1,1)
- 记录警告日志，提示用户检查数据
- 在脚本中添加`--force-spacing`选项覆盖默认值

### Risk 2: 评估脚本与训练不一致

**风险**: 评估脚本的数据预处理可能与训练时不一致，导致结果不可靠

**缓解措施**:
- 重用`BraTS2023Dataset`和相同的transforms
- 确保评估时使用与训练相同的patch提取逻辑
- 添加单元测试验证推理结果一致性

### Risk 3: 性能回归

**风险**: 训练后评估可能需要较长时间（尤其是完整数据集）

**缓解措施**:
- 添加`--quick`标志支持在子集上快速验证
- 显示进度条，用户可见评估进度
- 支持checkpoint断点续传（可选，未来优化）

## Migration Plan

### 阶段1: 准备（向后兼容）
1. 添加`BraTS2023Dataset.get_spacing()`方法
2. 创建`scripts/evaluate_hd95.py`脚本
3. 测试新脚本在当前checkpoint上可运行

### 阶段2: 部署（移除旧代码）
1. 从`trainer.py`移除HD95计算
2. 更新文档，说明新的两步流程
3. 运行完整训练，验证速度提升

### 阶段3: 验证（对比结果）
1. 对比修改前后的HD95数值（应相同或更准确）
2. 对比训练速度（应显著提升）
3. 生成标准HD95评估报告

### 回滚计划
如果新方案出现问题：
- 恢复`trainer.py`中的HD95计算
- 保留`evaluate_hd95.py`作为可选工具
- 提交bug fix，重新优化

## Open Questions

1. **Q**: BraTS 2023数据集的spacing范围是多少？是否需要归一化？
   - **A**: 需要实际读取几个样本验证，通常在0.5-1.5mm之间

2. **Q**: 评估脚本是否需要支持多GPU？
   - **A**: 初始版本不支持（评估时间可接受），未来可根据需求添加

3. **Q**: HD95评估是否应该包含Dice指标（一站式报告）？
   - **A**: 是的，评估脚本应同时输出Dice和HD95，方便对比

4. **Q**: 是否需要保存每个样本的详细结果（用于统计分析）？
   - **A**: 初始版本只输出平均值，详细结果可通过`--verbose`选项获取
