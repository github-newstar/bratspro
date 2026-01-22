# HD95评估优化 - 实现任务清单

## 1. 数据集Spacing读取
- [ ] 1.1 在`BraTS2023Dataset`中添加`get_spacing(patient_id: str) -> tuple`方法
- [ ] 1.2 从NIfTI头信息（`img_nii.header.get_zooms()`）读取spacing
- [ ] 1.3 添加单元测试验证spacing读取正确性

## 2. HD95评估脚本
- [ ] 2.1 创建`scripts/evaluate_hd95.py`脚本
- [ ] 2.2 实现加载最佳checkpoint的逻辑
- [ ] 2.3 实现在完整验证集上运行推理
- [ ] 2.4 使用真实spacing计算HD95指标
- [ ] 2.5 生成格式化的HD95评估报告（JSON + Markdown）

## 3. Trainer模块修改
- [ ] 3.1 从`UNet3DLightningModule.__init__`移除`self.val_hd95_metrics`
- [ ] 3.2 从`validation_step`移除HD95计算和日志记录
- [ ] 3.3 保留DiceLoss和DiceMetrics（训练时足够）
- [ ] 3.4 更新导入语句，移除`HD95Metrics`的导入（或改为可选）

## 4. 配置和文档
- [ ] 4.1 更新`experiments/configs/mvp.yaml`，添加HD95评估配置
- [ ] 4.2 在`README.md`或`docs/`添加HD95评估使用说明
- [ ] 4.3 更新训练流程文档，说明先训练后评估的两步流程

## 5. 测试和验证
- [ ] 5.1 测试`evaluate_hd95.py`脚本在Mac上可运行
- [ ] 5.2 对比修改前后的训练速度（应显著提升）
- [ ] 5.3 验证真实spacing与硬编码(1,1,1)的HD95数值差异
- [ ] 5.4 确保现有单元测试通过

## 6. 可选优化
- [ ] 6.1 添加`--quick`标志，支持在子集上快速验证
- [ ] 6.2 添加`--output-format`选项，支持JSON/CSV/Markdown输出
- [ ] 6.3 考虑添加HD95趋势图（多个checkpoint对比）
