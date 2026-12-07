"""对比已导出的 ONNX 与 RKNN 模型在相同输入下的输出差异（批量随机数据）。

与 `comparewithnpu.py` 的区别：
    * `comparewithnpu.py`：用一条真实观测（obs.txt）+ 现场构建 RKNN(FP) 仿真模型做对比；
    * 本脚本：加载已经导出好的 .rknn 文件，用多组随机数据做统计性精度评估。

用法：
    python check_diff.py
    python check_diff.py --onnx ../onnx_converter/exported/onnx_model.onnx \
        --rknn ./exported/rknn_model_ex.rknn --samples 20
    python check_diff.py --samples 10 --no-viz
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from rknn_utils import (
    calculate_metrics,
    generate_test_data,
    inference_onnx,
    inference_rknn,
    load_onnx_model,
    load_rknn_model,
    print_metrics,
    print_per_joint_error,
)

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_ONNX_MODEL = os.path.normpath(
    os.path.join(HERE, '..', 'onnx_converter', 'exported', 'onnx_model.onnx')
)
DEFAULT_RKNN_MODEL = os.path.join(HERE, 'exported', 'rknn_model_ex.rknn')
DEFAULT_IMAGE = os.path.join(HERE, 'comparison.png')


def visualize_comparison(onnx_outputs, rknn_outputs, save_path='comparison.png'):
    """可视化 ONNX 与 RKNN 的输出对比与误差热力图。"""
    num_samples = min(5, onnx_outputs.shape[0])  # 最多显示 5 个样本
    num_joints = onnx_outputs.shape[1]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    x = np.arange(num_joints)

    # 子图1: 输出对比
    for i in range(num_samples):
        axes[0].plot(x, onnx_outputs[i], 'o-', label=f'ONNX Sample {i+1}',
                     alpha=0.7, linewidth=2)
        axes[0].plot(x, rknn_outputs[i], 's--', label=f'RKNN Sample {i+1}',
                     alpha=0.7, linewidth=2)

    axes[0].set_xlabel('Joint Index', fontsize=12)
    axes[0].set_ylabel('Joint Angle', fontsize=12)
    axes[0].set_title('ONNX vs RKNN Output Comparison', fontsize=14, fontweight='bold')
    axes[0].legend(loc='best', fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)

    # 子图2: 误差热力图
    abs_errors = np.abs(onnx_outputs - rknn_outputs)
    sns.heatmap(abs_errors[:min(10, abs_errors.shape[0])],
                annot=True, fmt='.4f', cmap='YlOrRd',
                ax=axes[1], cbar_kws={'label': 'Absolute Error'})
    axes[1].set_xlabel('Joint Index', fontsize=12)
    axes[1].set_ylabel('Sample Index', fontsize=12)
    axes[1].set_title('Absolute Error Heatmap', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {save_path}")
    plt.close()


def compare_models(onnx_path, rknn_path, num_samples=10,
                   visualize=True, image_path=DEFAULT_IMAGE):
    """主流程：加载两个模型 -> 批量推理 -> 计算误差 -> 可视化。"""
    print("=" * 60)
    print("开始模型对比")
    print("=" * 60)

    # 1. 加载模型
    print("[1/5] 加载模型...")
    onnx_session = load_onnx_model(onnx_path)
    rknn_model = load_rknn_model(rknn_path)

    # 2. 生成测试数据
    print("[2/5] 生成测试数据...")
    test_data = generate_test_data(num_samples=num_samples, obs_dim=270)

    # 3. 模型推理
    print("[3/5] 执行模型推理...")
    onnx_outputs_list = []
    rknn_outputs_list = []
    for i in range(num_samples):
        onnx_outputs_list.append(inference_onnx(onnx_session, test_data[i:i + 1]))
        rknn_outputs_list.append(inference_rknn(rknn_model, test_data[i:i + 1]))
        print(f"  Sample {i+1}/{num_samples} completed")

    onnx_outputs = np.vstack(onnx_outputs_list)
    rknn_outputs = np.vstack(rknn_outputs_list)

    print(f"✓ ONNX outputs shape: {onnx_outputs.shape}")
    print(f"✓ RKNN outputs shape: {rknn_outputs.shape}")

    # 4. 计算误差
    print("[4/5] 计算误差指标...")
    metrics = calculate_metrics(onnx_outputs, rknn_outputs)
    print_metrics(metrics)
    print_per_joint_error(onnx_outputs, rknn_outputs)

    # 5. 可视化
    if visualize:
        print("[5/5] 生成可视化结果...")
        visualize_comparison(onnx_outputs, rknn_outputs, save_path=image_path)

    rknn_model.release()

    print("=" * 60)
    print("模型对比完成！")
    print("=" * 60)

    return metrics, onnx_outputs, rknn_outputs


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare ONNX and RKNN model outputs.')
    parser.add_argument('--onnx', default=DEFAULT_ONNX_MODEL, help='ONNX 模型路径')
    parser.add_argument('--rknn', default=DEFAULT_RKNN_MODEL, help='RKNN 模型路径')
    parser.add_argument('--samples', type=int, default=10, help='测试样本数量')
    parser.add_argument('--no-viz', action='store_true', help='不生成可视化图')
    parser.add_argument('--output', default=DEFAULT_IMAGE, help='可视化输出路径')
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        metrics, onnx_outputs, rknn_outputs = compare_models(
            onnx_path=args.onnx,
            rknn_path=args.rknn,
            num_samples=args.samples,
            visualize=not args.no_viz,
            image_path=args.output,
        )

        # 保存结果到文件（与可视化图同目录）
        output_dir = os.path.dirname(os.path.abspath(args.output))
        results_path = os.path.join(output_dir, 'comparison_results.npz')

        np.savez(results_path,
                 onnx_outputs=onnx_outputs,
                 rknn_outputs=rknn_outputs,
                 **{k: v for k, v in metrics.items() if not isinstance(v, np.ndarray)})
        print(f"✓ Results saved to: {results_path}")

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
