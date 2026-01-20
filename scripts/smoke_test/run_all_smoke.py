#!/usr/bin/env python3
"""
批量冒烟测试脚本

快速验证所有模型（Exp0/Exp1/Exp2）的代码是否能正常运行
预计总时间: ~10分钟 (Mac MPS)

Usage:
    python scripts/smoke_test/run_all_smoke.py
"""

import subprocess
import sys
import time
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent


def run_smoke_test(exp_name, script_path):
    """运行单个冒烟测试"""
    print(f"\n{'='*70}")
    print(f"🔥 运行: {exp_name}")
    print(f"{'='*70}\n")

    start_time = time.time()

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(PROJECT_ROOT),
        check=False,
    )

    elapsed_time = time.time() - start_time

    status = "✅ 通过" if result.returncode == 0 else "❌ 失败"
    print(f"\n{status} (用时: {elapsed_time:.1f}秒)")

    return result.returncode == 0, elapsed_time


def main():
    print("=" * 70)
    print("🚀 批量冒烟测试")
    print("=" * 70)
    print("\n测试说明:")
    print("  - 每个实验使用1%数据, 5 epochs")
    print("  - 目的是验证代码能运行，不是获得好结果")
    print("  - Dice低是正常的，只要不报错就算通过")
    print(f"  - 预计总时间: ~10分钟 (Mac MPS)")

    # 定义测试列表
    tests = [
        ("Exp0: MONAI SegResNet", PROJECT_ROOT / "scripts/smoke_test/exp0_smoke.py"),
        ("Exp1: Standard CNN", PROJECT_ROOT / "scripts/smoke_test/exp1_smoke.py"),
        ("Exp2: BiMamba", PROJECT_ROOT / "scripts/smoke_test/exp2_smoke.py"),
    ]

    # 运行所有测试
    results = {}
    total_start_time = time.time()

    for exp_name, script_path in tests:
        success, elapsed = run_smoke_test(exp_name, script_path)
        results[exp_name] = {"success": success, "time": elapsed}

    total_time = time.time() - total_start_time

    # 打印总结
    print("\n" + "=" * 70)
    print("📊 冒烟测试总结")
    print("=" * 70)

    all_passed = True
    for exp_name, result in results.items():
        status = "✅ 通过" if result["success"] else "❌ 失败"
        time_str = f"{result['time']:.1f}秒"
        print(f"{exp_name:30s} {status:10s} ({time_str})")
        if not result["success"]:
            all_passed = False

    print(f"\n总用时: {total_time/60:.1f}分钟")

    # 决策建议
    print("\n" + "=" * 70)
    print("💡 下一步建议")
    print("=" * 70)

    if all_passed:
        print("✅ 所有冒烟测试通过！")
        print("\n可以继续进行:")
        print("  1. 中等规模实验 (10%%数据, 50 epochs)")
        print("     python scripts/run_stage1_experiments.py --data_subset 0.1 --max_epochs 50")
        print("\n  2. 或者在Linux GPU上运行完整实验")
        return 0
    else:
        print("❌ 部分测试失败，请检查错误信息")
        failed_tests = [name for name, res in results.items() if not res["success"]]
        print(f"\n失败的实验: {', '.join(failed_tests)}")
        return 1


if __name__ == "__main__":
    exit(main())
