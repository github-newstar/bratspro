#!/usr/bin/env python3
"""
批量运行阶段1实验脚本

并行运行Exp0/Exp1/Exp2，用于快速验证流程和筛选方向。

Usage:
    # 运行所有实验 (Mac快速验证)
    python scripts/run_stage1_experiments.py --data_subset 0.01 --max_epochs 5 --batch_size 1

    # 中等规模验证 (Linux GPU)
    python scripts/run_stage1_experiments.py --data_subset 0.1 --max_epochs 50 --batch_size 2
"""

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="批量运行阶段1实验 (Exp0/Exp1/Exp2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--data_subset",
        type=float,
        default=0.01,
        help="数据集子集比例",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=5,
        help="最大训练轮数",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="批次大小",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="并行运行所有实验 (需要足够内存)",
    )

    return parser.parse_args()


def run_experiment(exp_name, script_name, args):
    """运行单个实验"""
    cmd = [
        sys.executable,
        f"scripts/{script_name}",
        "--data_subset", str(args.data_subset),
        "--max_epochs", str(args.max_epochs),
        "--batch_size", str(args.batch_size),
    ]

    print(f"\n{'='*70}")
    print(f"开始运行: {exp_name}")
    print(f"{'='*70}")
    print(f"命令: {' '.join(cmd)}")
    print()

    result = subprocess.run(cmd, check=False)
    return result.returncode == 0


def main():
    args = parse_args()

    print("=" * 70)
    print("阶段1实验批量运行")
    print("=" * 70)
    print(f"\n配置:")
    print(f"  数据子集: {args.data_subset * 100:.0f}%")
    print(f"  最大轮数: {args.max_epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  并行运行: {'是' if args.parallel else '否'}")

    # 定义实验
    experiments = [
        ("Exp0: MONAI SegResNet", "exp0_monai_baseline.py"),
        ("Exp1: Standard CNN", "exp1_cnn_baseline.py"),
        ("Exp2: BiMamba", "exp2_bimamba.py"),
    ]

    if args.parallel:
        # 并行运行
        print("\n⚠️  并行模式需要足够内存，建议在GPU环境运行")
        processes = []

        for exp_name, script in experiments:
            cmd = [
                sys.executable,
                f"scripts/{script}",
                "--data_subset", str(args.data_subset),
                "--max_epochs", str(args.max_epochs),
                "--batch_size", str(args.batch_size),
            ]
            p = subprocess.Popen(cmd)
            processes.append((exp_name, p))

        # 等待所有进程完成
        for exp_name, p in processes:
            p.wait()
            status = "✅ 成功" if p.returncode == 0 else "❌ 失败"
            print(f"\n{exp_name}: {status}")
    else:
        # 串行运行
        results = {}
        for exp_name, script in experiments:
            success = run_experiment(exp_name, script, args)
            results[exp_name] = success

        # 总结
        print("\n" + "=" * 70)
        print("实验完成总结")
        print("=" * 70)

        for exp_name, success in results.items():
            status = "✅ 成功" if success else "❌ 失败"
            print(f"{exp_name}: {status}")

        # 决策建议
        print("\n" + "=" * 70)
        print("决策建议")
        print("=" * 70)

        if results.get("Exp2: BiMamba", False):
            print("✅ BiMamba实验成功，建议继续阶段2实验")
        else:
            print("⚠️  BiMamba实验失败，请检查实现")

        if results.get("Exp1: Standard CNN", False) and results.get("Exp2: BiMamba", False):
            print("✅ 所有baseline实验完成，可以进行性能对比")


if __name__ == "__main__":
    main()
