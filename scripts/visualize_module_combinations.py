#!/usr/bin/env python3
"""
模块组合树可视化

展示不同模块如何组合，以及推荐的并行实验方案
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def draw_tree(ax, x, y, width, height, text, color, fontsize=10):
    """绘制树节点"""
    box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                         boxstyle="round,pad=0.05", edgecolor='black',
                         facecolor=color, linewidth=1.5)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color='white' if color in ['#1f77b4', '#2ca02c', '#9467bd', '#8c564b'] else 'black')
    return box

def draw_arrow(ax, x1, y1, x2, y2, text=''):
    """绘制连接箭头"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->', mutation_scale=15,
                           linewidth=2, color='#555555')
    ax.add_patch(arrow)
    if text:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x, mid_y, text, ha='center', va='center',
               fontsize=8, bbox=dict(boxstyle='round,pad=0.3',
               facecolor='white', edgecolor='none', alpha=0.8))

def create_module_combination_tree():
    """创建模块组合树"""

    fig, ax = plt.subplots(1, 1, figsize=(18, 12))
    ax.set_xlim(-1, 19)
    ax.set_ylim(-1, 13)
    ax.axis('off')

    # 标题
    ax.text(9, 12.5, '模块化3D U-Net 组合树',
           ha='center', va='top', fontsize=18, fontweight='bold')
    ax.text(9, 12, '并行实验方案设计指南', ha='center', va='top', fontsize=12)

    # ============ Level 0: 根节点 ============
    draw_tree(ax, 9, 11, 3, 0.6, 'ModularUNet3D', '#d62728', fontsize=12)

    # ============ Level 1: 主要组件 ============
    components = [
        ('Encoder\n(编码器)', 2, 9.5, '#1f77b4'),
        ('Bottleneck\n(瓶颈层)', 6, 9.5, '#ff7f0e'),
        ('Skip\n(跳跃连接)', 10, 9.5, '#2ca02c'),
        ('Decoder\n(解码器)', 14, 9.5, '#9467bd'),
    ]

    for text, x, y, color in components:
        draw_tree(ax, x, y, 2.2, 0.8, text, color, fontsize=10)
        draw_arrow(ax, 9, 10.7, x, y + 0.4)

    # ============ Level 2: 具体模块选项 ============

    # Encoder 选项
    encoders = [
        ('Standard\nConv', 0.5, 7.5, '#aec7e8'),
        ('DIDC\nModule', 2.5, 7.5, '#6baed6'),
        ('(Lightweight)', 2.5, 6.8, '#deebf7', 8),
    ]
    for text, x, y, color, *fs in encoders:
        fontsize = fs[0] if fs else 9
        draw_tree(ax, x, y, 1.5, 0.6, text, color, fontsize=fontsize)
        draw_arrow(ax, 2, 9.1, x, y + 0.3)

    # Bottleneck 选项 (重点!)
    bottlenecks = [
        ('Standard\nConv', 4.5, 7.5, '#ffd92b'),
        ('Bidirectional\nMamba', 6.5, 7.5, '#fdbf6f'),
        ('(2方向)', 6.5, 6.8, '#fee391', 8),
        ('TriOriented\nMamba', 5.5, 6.2, '#e6550d'),
        ('(3方向)', 5.5, 5.5, '#fd8d3c', 8),
        ('DRBD\nMamba', 7.5, 6.2, '#a63603'),
        ('(3/6方向)', 7.5, 5.5, '#d94801', 8),
    ]
    for text, x, y, color, *fs in bottlenecks:
        fontsize = fs[0] if fs else 9
        draw_tree(ax, x, y, 1.5, 0.6, text, color, fontsize=fontsize)
        if y > 6.5:
            draw_arrow(ax, 6, 9.1, x, y + 0.3)

    # Skip 选项
    skips = [
        ('Direct\n(直接)', 9, 7.5, '#a1d99b'),
        ('AGFM\n(融合)', 11, 7.5, '#74c476'),
    ]
    for text, x, y, color in skips:
        draw_tree(ax, x, y, 1.5, 0.6, text, color, fontsize=9)
        draw_arrow(ax, 10, 9.1, x, y + 0.3)

    # Decoder 选项
    decoders = [
        ('Standard\nConv', 12.5, 7.5, '#bcbddc'),
        ('DIDC\nModule', 14.5, 7.5, '#9e9ac8'),
        ('(Lightweight)', 14.5, 6.8, '#efedf5', 8),
    ]
    for text, x, y, color, *fs in decoders:
        fontsize = fs[0] if fs else 9
        draw_tree(ax, x, y, 1.5, 0.6, text, color, fontsize=fontsize)
        draw_arrow(ax, 14, 9.1, x, y + 0.3)

    # ============ Level 3: 推荐组合 (Stage1-4) ============
    stages = [
        ('Stage1\n轻量Baseline', 2, 4, 'DIDC + Standard + Direct + DIDC\n参数: ~1.1M | 特点: 最轻量', '#ccebc5'),
        ('Stage2\n双向Mamba', 6, 4, 'DIDC + BiMamba + Direct + DIDC\n参数: ~2.9M | 特点: 双向序列', '#fed9a6'),
        ('Stage3\n三向Mamba+AGFM', 10, 4, 'DIDC + TriOri + AGFM + DIDC\n参数: ~2.6M | 特点: 多方向+融合', '#fd8d3c'),
        ('Stage4\nDRBD方向感知', 14, 4, 'DIDC + DRBD-6Dir + AGFM + DIDC\n参数: ~3.6M | 特点: 6方向+注意力', '#e6550d'),
    ]

    for title, x, y, desc, color in stages:
        # 主框
        draw_tree(ax, x, y + 0.5, 3.5, 1.2, title, color, fontsize=11)
        # 描述文字
        ax.text(x, y - 0.3, desc, ha='center', va='top', fontsize=8,
               bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                        edgecolor=color, linewidth=2, alpha=0.9))

    # 连接线
    draw_arrow(ax, 2.5, 6.5, 2, 4.6, 'Stage1')
    draw_arrow(ax, 6.5, 6.5, 6, 4.6, 'Stage2')
    draw_arrow(ax, 5.5, 4.9, 10, 4.6, 'Stage3')
    draw_arrow(ax, 7.5, 4.9, 14, 4.6, 'Stage4')

    # ============ 图例 ============
    legend_y = 1.5
    ax.text(1, legend_y + 0.5, '【模块类型】', fontsize=11, fontweight='bold')

    legend_items = [
        ('CNN基础', '#aec7e8'),
        ('DIDC轻量', '#6baed6'),
        ('Mamba序列', '#fdbf6f'),
        ('方向感知', '#a63603'),
        ('AGFM融合', '#74c476'),
    ]

    for i, (text, color) in enumerate(legend_items):
        x = 1 + i * 2.2
        draw_tree(ax, x, legend_y, 1.8, 0.4, text, color, fontsize=8)

    plt.tight_layout()
    output_path = "experiments/figures/module_combination_tree.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 模块组合树已保存: {output_path}")
    plt.close()


def create_experiment_matrix():
    """创建实验配置矩阵"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.axis('off')

    ax.text(0.5, 0.95, '并行实验配置矩阵',
           ha='center', va='top', fontsize=16, fontweight='bold',
           transform=ax.transAxes)

    # 表头
    headers = ['实验ID', 'Encoder', 'Bottleneck', 'Skip', 'Decoder',
               '参数量', '预期Dice', '训练时间', '特点']

    y_start = 0.88
    col_width = 0.11
    row_height = 0.08

    # 绘制表头
    for i, header in enumerate(headers):
        x = 0.02 + i * col_width
        box = FancyBboxPatch((x, y_start), col_width - 0.01, row_height,
                             boxstyle="round,pad=0.02",
                             facecolor='#4a4a4a', edgecolor='black')
        ax.add_patch(box)
        ax.text(x + (col_width - 0.01) / 2, y_start + row_height / 2,
               header, ha='center', va='center', fontsize=10,
               fontweight='bold', color='white', transform=ax.transAxes)

    # 实验配置
    experiments = [
        {
            'id': 'Exp1', 'enc': 'Standard', 'bn': 'Standard', 'skip': 'Direct',
            'dec': 'Standard', 'params': '0.8M', 'dice': '0.75-0.78', 'time': '1x',
            'feature': '纯CNN baseline'
        },
        {
            'id': 'Exp2', 'enc': 'DIDC', 'bn': 'Standard', 'skip': 'Direct',
            'dec': 'DIDC', 'params': '1.1M', 'dice': '0.78-0.82', 'time': '1.2x',
            'feature': 'Stage1: 轻量DIDC'
        },
        {
            'id': 'Exp3', 'enc': 'DIDC', 'bn': 'BiMamba', 'skip': 'Direct',
            'dec': 'DIDC', 'params': '2.9M', 'dice': '0.82-0.86', 'time': '1.5x',
            'feature': 'Stage2: 双向Mamba'
        },
        {
            'id': 'Exp4', 'enc': 'DIDC', 'bn': 'TriOri', 'skip': 'Direct',
            'dec': 'DIDC', 'params': '2.6M', 'dice': '0.84-0.88', 'time': '1.6x',
            'feature': 'Stage3: 三向扫描'
        },
        {
            'id': 'Exp5', 'enc': 'DIDC', 'bn': 'TriOri', 'skip': 'AGFM',
            'dec': 'DIDC', 'params': '2.6M', 'dice': '0.86-0.90', 'time': '1.8x',
            'feature': 'Stage3+AGFM: 融合增强'
        },
        {
            'id': 'Exp6', 'enc': 'DIDC', 'bn': 'DRBD-3', 'skip': 'Direct',
            'dec': 'DIDC', 'params': '3.1M', 'dice': '0.85-0.89', 'time': '1.7x',
            'feature': 'DRBD-3Dir: 方向感知'
        },
        {
            'id': 'Exp7', 'enc': 'DIDC', 'bn': 'DRBD-3', 'skip': 'AGFM',
            'dec': 'DIDC', 'params': '3.1M', 'dice': '0.87-0.91', 'time': '1.9x',
            'feature': 'DRBD-3Dir+AGFM'
        },
        {
            'id': 'Exp8', 'enc': 'DIDC', 'bn': 'DRBD-6', 'skip': 'Direct',
            'dec': 'DIDC', 'params': '3.6M', 'dice': '0.87-0.91', 'time': '2.0x',
            'feature': 'DRBD-6Dir: 完整方向'
        },
        {
            'id': 'Exp9', 'enc': 'DIDC', 'bn': 'DRBD-6', 'skip': 'AGFM',
            'dec': 'DIDC', 'params': '3.6M', 'dice': '0.89-0.93', 'time': '2.2x',
            'feature': 'Stage4: 最强配置'
        },
    ]

    # 颜色映射
    colors = ['#e0f3f8', '#fee391', '#fe9929', '#d95f0e', '#993404']

    for i, exp in enumerate(experiments):
        y = y_start - (i + 1) * row_height
        color = colors[min(i, len(colors) - 1)]

        # ID列
        box = FancyBboxPatch((0.02, y), col_width - 0.01, row_height - 0.01,
                             boxstyle="round,pad=0.02",
                             facecolor='#4a4a4a', edgecolor='black')
        ax.add_patch(box)
        ax.text(0.02 + (col_width - 0.01) / 2, y + (row_height - 0.01) / 2,
               exp['id'], ha='center', va='center', fontsize=10,
               fontweight='bold', color='white', transform=ax.transAxes)

        # 其他列
        values = [exp['enc'], exp['bn'], exp['skip'], exp['dec'],
                 exp['params'], exp['dice'], exp['time'], exp['feature']]

        for j, val in enumerate(values):
            x = 0.02 + (j + 1) * col_width
            box = FancyBboxPatch((x, y), col_width - 0.01, row_height - 0.01,
                                boxstyle="round,pad=0.02",
                                facecolor=color, edgecolor='black', alpha=0.8)
            ax.add_patch(box)
            fontsize = 9 if j < 7 else 8
            ax.text(x + (col_width - 0.01) / 2, y + (row_height - 0.01) / 2,
                   val, ha='center', va='center', fontsize=fontsize,
                   transform=ax.transAxes)

    # 推荐标记
    ax.text(0.5, 0.02, '💡 推: Exp2(快速验证) → Exp5(性价比) → Exp9(极致性能)',
           ha='center', va='bottom', fontsize=11,
           bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow',
                    edgecolor='orange', linewidth=2),
           transform=ax.transAxes)

    plt.tight_layout()
    output_path = "experiments/figures/experiment_config_matrix.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 实验配置矩阵已保存: {output_path}")
    plt.close()


def create_parallel_experiment_plan():
    """创建并行实验执行计划"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.axis('off')

    ax.text(0.5, 0.96, '并行实验执行计划',
           ha='center', va='top', fontsize=16, fontweight='bold',
           transform=ax.transAxes)

    # 三个阶段
    phases = [
        {
            'name': '阶段1: 快速验证',
            'desc': '用少量数据和epoch快速筛选方向',
            'experiments': ['Exp1', 'Exp2', 'Exp3'],
            'config': 'subset=0.01, epochs=5, batch=1',
            'time': '每个实验~10分钟, 总计~30分钟',
            'color': '#a6cee3'
        },
        {
            'name': '阶段2: 中等规模',
            'desc': '用更多数据和epoch确定最优配置',
            'experiments': ['Exp4', 'Exp5', 'Exp6'],
            'config': 'subset=0.1, epochs=50, batch=2',
            'time': '每个实验~2小时, 总计~6小时',
            'color': '#fdbf6f'
        },
        {
            'name': '阶段3: 完整训练',
            'desc': '全量数据训练最优模型',
            'experiments': ['Exp7', 'Exp8', 'Exp9'],
            'config': 'full data, epochs=300, batch=2',
            'time': '每个实验~24小时, 总计~72小时',
            'color': '#fb9a99'
        },
    ]

    y_pos = 0.88

    for i, phase in enumerate(phases):
        # 阶段标题
        box = FancyBboxPatch((0.05, y_pos - 0.04), 0.9, 0.08,
                            boxstyle="round,pad=0.03",
                            facecolor=phase['color'], edgecolor='black',
                            linewidth=2)
        ax.add_patch(box)
        ax.text(0.5, y_pos, phase['name'],
               ha='center', va='center', fontsize=13, fontweight='bold',
               transform=ax.transAxes)

        # 阶段描述
        y_pos -= 0.06
        ax.text(0.5, y_pos, phase['desc'],
               ha='center', va='center', fontsize=10, style='italic',
               transform=ax.transAxes)

        # 详细信息
        y_pos -= 0.05
        info_y = y_pos

        # 实验列表
        ax.text(0.1, info_y, '📋 实验:', fontsize=10, fontweight='bold',
               transform=ax.transAxes)
        ax.text(0.18, info_y, ', '.join(phase['experiments']),
               fontsize=10, transform=ax.transAxes)

        # 配置
        y_pos -= 0.04
        ax.text(0.1, y_pos, '⚙️  配置:', fontsize=10, fontweight='bold',
               transform=ax.transAxes)
        ax.text(0.18, y_pos, phase['config'],
               fontsize=10, family='monospace',
               transform=ax.transAxes)

        # 时间估计
        y_pos -= 0.04
        ax.text(0.1, y_pos, '⏱️  时间:', fontsize=10, fontweight='bold',
               transform=ax.transAxes)
        ax.text(0.18, y_pos, phase['time'],
               fontsize=10, transform=ax.transAxes)

        y_pos -= 0.12

    # 底部提示
    y_pos = 0.08
    tips = """
    🎯 并行执行建议:
    1. 阶段内实验可并行运行 (需要3个GPU或分批运行)
    2. 每个阶段完成后分析结果,再进入下一阶段
    3. Mac训练仅供参考,最终验证请在GPU上运行
    4. 使用WandB/MLflow追踪实验结果
    """

    ax.text(0.5, y_pos, tips, ha='center', va='center', fontsize=9,
           bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow',
                    edgecolor='gray', linewidth=1),
           transform=ax.transAxes, family='monospace')

    plt.tight_layout()
    output_path = "experiments/figures/parallel_experiment_plan.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 并行实验计划已保存: {output_path}")
    plt.close()


def create_all():
    """创建所有可视化"""
    print("=" * 60)
    print("生成模块组合与实验规划可视化")
    print("=" * 60)

    create_module_combination_tree()
    create_experiment_matrix()
    create_parallel_experiment_plan()

    print("\n" + "=" * 60)
    print("✅ 所有可视化已生成")
    print("=" * 60)


if __name__ == "__main__":
    create_all()
