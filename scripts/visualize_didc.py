"""
DIDC模块卷积核可视化示例（新结构）

新结构: 1×1×1, 3×3×3(d1), 3×3×3(d2), 5×5×5(d2)
"""


def visualize_didc_branches():
    """打印DIDC模块的4个分支详细配置"""

    print("=" * 70)
    print("DIDC模块 - 卷积核详细配置 (新结构)")
    print("=" * 70)

    # 假设配置
    in_channels = 32
    out_channels = 64
    reduced_channels = 16  # in_channels / 2

    print(f"\n📋 基本配置:")
    print(f"   输入通道: {in_channels}")
    print(f"   输出通道: {out_channels}")
    print(f"   中间通道: {reduced_channels}")

    print(f"\n" + "=" * 70)
    print("4个并行分支的详细配置")
    print("=" * 70)

    branches = [
        {
            "name": "分支1",
            "kernel": "1×1×1",
            "type": "标准卷积",
            "dilation": 1,
            "padding": 0,
            "receptive_field": "1×1×1",
            "desc": "1×1核，逐点特征处理"
        },
        {
            "name": "分支2",
            "kernel": "3×3×3",
            "type": "3D-DSC",
            "dilation": 1,
            "padding": 1,
            "receptive_field": "3×3×3",
            "desc": "标准3×3核，基础特征提取"
        },
        {
            "name": "分支3",
            "kernel": "3×3×3",
            "type": "3D-DSC",
            "dilation": 2,
            "padding": 2,
            "receptive_field": "5×5×5",
            "desc": "空洞3×3核，扩大感受野"
        },
        {
            "name": "分支4",
            "kernel": "5×5×5",
            "type": "3D-DSC",
            "dilation": 2,
            "padding": 4,
            "receptive_field": "9×9×9",
            "desc": "大核+空洞，最大感受野"
        },
    ]

    for i, branch in enumerate(branches, 1):
        print(f"\n📍 {branch['name']}")
        print(f"   卷积核: {branch['kernel']}")
        print(f"   类型: {branch['type']}")
        print(f"   空洞率: {branch['dilation']}")
        print(f"   Padding: {branch['padding']}")
        print(f"   有效感受野: {branch['receptive_field']}")
        print(f"   说明: {branch['desc']}")

        # 计算这个分支的参数量
        k = int(branch['kernel'][0])

        if branch['type'] == '标准卷积':
            # 1×1×1标准卷积
            params = 1 * 1 * 1 * reduced_channels * reduced_channels
            print(f"   参数量: {params:,} (标准卷积)")
        else:
            # 3D-DSC参数
            depthwise_params = k**3 * reduced_channels
            pointwise_params = reduced_channels * reduced_channels
            total = depthwise_params + pointwise_params
            print(f"   参数量: {depthwise_params:,} (DW) + {pointwise_params:,} (PW) = {total:,}")

    print(f"\n" + "=" * 70)
    print("📊 感受野可视化")
    print("=" * 70)

    print("\n分支1 (1×1×1) - 感受野 1×1:")
    print("┌─┐")
    print("│■│")
    print("└─┘")

    print("\n分支2 (3×3×3, dil=1) - 感受野 3×3:")
    print("┌───┐")
    print("│■■■│")
    print("│■■■│")
    print("│■■■│")
    print("└───┘")

    print("\n分支3 (3×3×3, dil=2) - 感受野 5×5:")
    print("┌─────┐")
    print("│■ ⋅ ■│")
    print("│ ⋅■ ⋅ │")
    print("│■ ⋅ ■│")
    print("│ ⋅■ ⋅ │")
    print("└─────┘")

    print("\n分支4 (5×5×5, dil=2) - 感受野 9×9:")
    print("┌─────┬───┬─────┐")
    print("│■ ⋅ ⋅ │ ⋅ │ ⋅ ■│")
    print("│ ⋅ ■ ⋅ │ ⋅ │ ⋅ ⋅ │")
    print("│ ⋅ ⋅ ⋅ │ ⋅ │ ⋅ ⋅ │")
    print("│ ⋅ ■ ⋅ │ ⋅ │ ⋅ ■│")
    print("│■ ⋅ ⋅ │ ⋅ │ ⋅ ⋅ │")
    print("│ ⋅ ■ ⋅ │ ⋅ │ ⋅ ⋅ │")
    print("│ ⋅ ⋅ ⋅ │ ⋅ │ ■ ⋅│")
    print("│ ⋅ ■ ⋅ │ ⋅ │ ⋅ ⋅ │")
    print("└─────┴───┴─────┘")

    print(f"\n" + "=" * 70)
    print("📐 参数量详细计算")
    print("=" * 70)

    # 重新计算精确参数量
    print(f"\n输入: {in_channels} 通道")
    print(f"输出: {out_channels} 通道")

    # 第1层：降维
    params_1x1 = 1 * in_channels * reduced_channels
    print(f"\n1️⃣ 降维卷积 (1×1×1):")
    print(f"   {in_channels} → {reduced_channels}")
    print(f"   参数量: {params_1x1:,}")

    # 第2层：4个分支
    print(f"\n2️⃣ 4个并行分支 (输入 {reduced_channels} 通道):")

    total_branch_params = 0

    # 分支1: 1×1×1 标准卷积
    branch1_params = 1 * reduced_channels * reduced_channels
    total_branch_params += branch1_params
    print(f"   分支1 (1×1×1): {branch1_params:,} (标准卷积)")

    # 分支2: 3×3×3, dil=1
    dw_params = 3**3 * reduced_channels
    pw_params = reduced_channels * reduced_channels
    branch2_params = dw_params + pw_params
    total_branch_params += branch2_params
    print(f"   分支2 (3×3×3, dil=1): {dw_params:,} + {pw_params:,} = {branch2_params:,}")

    # 分支3: 3×3×3, dil=2
    branch3_params = dw_params + pw_params
    total_branch_params += branch3_params
    print(f"   分支3 (3×3×3, dil=2): {dw_params:,} + {pw_params:,} = {branch3_params:,}")

    # 分支4: 5×5×5, dil=2
    dw_params = 5**3 * reduced_channels
    pw_params = reduced_channels * reduced_channels
    branch4_params = dw_params + pw_params
    total_branch_params += branch4_params
    print(f"   分支4 (5×5×5, dil=2): {dw_params:,} + {pw_params:,} = {branch4_params:,}")

    print(f"   4个分支总计: {total_branch_params:,}")

    # 第3层：融合
    params_fusion = 1 * (reduced_channels * 4) * out_channels
    print(f"\n3️⃣ 融合卷积 (1×1×1):")
    print(f"   {reduced_channels * 4} → {out_channels}")
    print(f"   参数量: {params_fusion:,}")

    # DIDC总计
    total_didc = params_1x1 + total_branch_params + params_fusion
    print(f"\n📊 DIDC模块总参数量: {total_didc:,}")

    # 对比标准DoubleConv
    print(f"\n🔄 标准DoubleConv3D对比:")
    # 两个3×3×3卷积，每个需要参数: k³ × C_in × C_out
    conv1_params = 3**3 * in_channels * out_channels  # 第一次
    conv2_params = 3**3 * out_channels * out_channels  # 第二次
    total_double = conv1_params + conv2_params
    print(f"   标准卷积参数: {total_double:,}")

    print(f"\n💡 轻量化效果:")
    reduction = (1 - total_didc / total_double) * 100
    print(f"   参数减少: {reduction:.1f}%")
    print(f"   绝对节省: {total_double - total_didc:,} 参数")

    print(f"\n" + "=" * 70)
    print("📋 新旧结构对比")
    print("=" * 70)

    print("\n旧结构 (4个分支):")
    print("  分支1: 3×3×3, dil=1  →  688 参数")
    print("  分支2: 3×3×3, dil=2  →  688 参数")
    print("  分支3: 5×5×5, dil=1  →  2,256 参数")
    print("  分支4: 5×5×5, dil=2  →  2,256 参数")
    print("  总计: 5,888 参数")
    print("  DIDC总参数: 10,496")

    print("\n新结构 (4个分支):")
    print("  分支1: 1×1×1        →  256 参数 ✨ (轻量!)")
    print("  分支2: 3×3×3, dil=1  →  688 参数")
    print("  分支3: 3×3×3, dil=2  →  688 参数")
    print("  分支4: 5×5×5, dil=2  →  2,256 参数")
    print("  总计: 3,888 参数 (-34%)")
    print("  DIDC总参数: 8,784 (-16.2%)")

    print(f"\n" + "=" * 70)
    print("✅ DIDC模块卷积核解析完成！")
    print("=" * 70)


if __name__ == "__main__":
    visualize_didc_branches()
