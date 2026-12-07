"""ONNX -> RKNN 转换，并同时对比 ONNX / RKNN(无量化) / RKNN(量化) 的精度。

一条命令完成「转换 + 精度校验」：

1. 用同一份 ONNX 分别构建 RKNN(无量化, FP) 与 RKNN(量化, INT8) 两个模型；
2. 使用固定随机种子生成的测试数据，分别做 ONNX / RKNN(FP) / RKNN(Quant) 推理；
3. 打印误差指标（MAE / RMSE / 相对误差 / 余弦相似度）与逐关节误差；
4. 生成误差热力图，保存原始输出到 .npz；
5. 导出量化后的 .rknn 模型。

用法：
    python convert_withcompare.py
    python convert_withcompare.py --onnx ../onnx_converter/exported/onnx_model.onnx \
        --rknn ./exported/rknn_model_ex.rknn --dataset ./dataset.txt --samples 20
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from rknn.api import RKNN

from rknn_utils import (
    calculate_metrics,
    generate_test_data,
    inference_onnx,
    inference_rknn,
    load_onnx_model,
    print_metrics,
    print_per_joint_error,
)

HERE = os.path.dirname(os.path.abspath(__file__))

# --- 默认参数 ---
DEFAULT_ONNX_MODEL = os.path.normpath(
    os.path.join(HERE, '..', 'onnx_converter', 'exported', 'onnx_model.onnx')
)
DEFAULT_RKNN_MODEL = os.path.join(HERE, 'exported', 'rknn_model_ex.rknn')
DEFAULT_DATASET = os.path.join(HERE, 'dataset.txt')
DEFAULT_IMAGE = os.path.join(HERE, 'export_comparison.png')
DEFAULT_TARGET = 'rk3588'

INPUT_NAME = 'obs_history'
INPUT_SHAPE = [[1, 270]]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert ONNX to RKNN and compare ONNX / RKNN(FP) / RKNN(Quant) accuracy.')
    parser.add_argument('--onnx', default=DEFAULT_ONNX_MODEL, help='输入 ONNX 模型路径')
    parser.add_argument('--rknn', default=DEFAULT_RKNN_MODEL, help='输出的量化 .rknn 模型路径')
    parser.add_argument('--dataset', default=DEFAULT_DATASET, help='量化校准数据集列表（dataset.txt）')
    parser.add_argument('--target', default=DEFAULT_TARGET, help='目标平台，例如 rk3588')
    parser.add_argument('--samples', type=int, default=10, help='测试样本数量')
    parser.add_argument('--output', default=DEFAULT_IMAGE, help='对比图输出路径')
    parser.add_argument('--input-name', default=INPUT_NAME, help='模型输入节点名称')
    return parser.parse_args()


def visualize_comparison(onnx_outputs, rknn_fp_outputs, rknn_quant_outputs,
                         save_path='export_comparison.png'):
    """可视化 ONNX / RKNN(FP) / RKNN(Quant) 三种模型的输出对比与误差热力图。"""
    num_samples = min(3, onnx_outputs.shape[0])
    num_joints = onnx_outputs.shape[1]

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    # 子图1: 输出曲线对比
    x = np.arange(num_joints)
    for i in range(num_samples):
        axes[0].plot(x, onnx_outputs[i], 'o-', label=f'ONNX Sample {i+1}',
                     alpha=0.7, linewidth=2)
        axes[0].plot(x, rknn_fp_outputs[i], 's--', label=f'RKNN(FP) Sample {i+1}',
                     alpha=0.7, linewidth=2)
        axes[0].plot(x, rknn_quant_outputs[i], '^:', label=f'RKNN(Quant) Sample {i+1}',
                     alpha=0.7, linewidth=2)

    axes[0].set_xlabel('Joint Index', fontsize=12)
    axes[0].set_ylabel('Joint Angle', fontsize=12)
    axes[0].set_title('ONNX vs RKNN(FP) vs RKNN(Quantized) Output Comparison',
                      fontsize=14, fontweight='bold')
    axes[0].legend(loc='best', fontsize=7, ncol=3)
    axes[0].grid(True, alpha=0.3)

    # 子图2: RKNN(FP) 误差热力图
    abs_errors_fp = np.abs(onnx_outputs - rknn_fp_outputs)
    sns.heatmap(abs_errors_fp[:min(10, abs_errors_fp.shape[0])],
                annot=True, fmt='.4f', cmap='Blues',
                ax=axes[1], cbar_kws={'label': 'Absolute Error'})
    axes[1].set_xlabel('Joint Index', fontsize=12)
    axes[1].set_ylabel('Sample Index', fontsize=12)
    axes[1].set_title('ONNX vs RKNN(FP) - Absolute Error Heatmap',
                      fontsize=14, fontweight='bold')

    # 子图3: RKNN(Quant) 误差热力图
    abs_errors_quant = np.abs(onnx_outputs - rknn_quant_outputs)
    sns.heatmap(abs_errors_quant[:min(10, abs_errors_quant.shape[0])],
                annot=True, fmt='.4f', cmap='YlOrRd',
                ax=axes[2], cbar_kws={'label': 'Absolute Error'})
    axes[2].set_xlabel('Joint Index', fontsize=12)
    axes[2].set_ylabel('Sample Index', fontsize=12)
    axes[2].set_title('ONNX vs RKNN(Quantized) - Absolute Error Heatmap',
                      fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {save_path}")
    plt.close()


def compare_accuracy(rknn_fp, rknn_quant, onnx_session, test_data,
                     image_path, results_path):
    """对比 ONNX、RKNN(FP)、RKNN(Quant) 三个模型的精度。"""
    print("=" * 60)
    print("开始精度对比测试")
    print("=" * 60)

    num_samples = test_data.shape[0]

    # 1. ONNX 推理
    print("[1/3] ONNX模型推理...")
    onnx_outputs_list = []
    for i in range(num_samples):
        onnx_outputs_list.append(inference_onnx(onnx_session, test_data[i:i + 1]))
        print(f"  Sample {i+1}/{num_samples} completed")
    onnx_outputs = np.vstack(onnx_outputs_list)

    # 2. RKNN(无量化) 推理
    print("\n[2/3] RKNN(无量化)模型推理...")
    rknn_fp_outputs_list = []
    for i in range(num_samples):
        rknn_fp_outputs_list.append(inference_rknn(rknn_fp, test_data[i:i + 1]))
        print(f"  Sample {i+1}/{num_samples} completed")
    rknn_fp_outputs = np.vstack(rknn_fp_outputs_list)

    # 3. RKNN(量化) 推理
    print("[3/3] RKNN(量化)模型推理...")
    rknn_quant_outputs_list = []
    for i in range(num_samples):
        rknn_quant_outputs_list.append(inference_rknn(rknn_quant, test_data[i:i + 1]))
        print(f"  Sample {i+1}/{num_samples} completed")
    rknn_quant_outputs = np.vstack(rknn_quant_outputs_list)

    print(f"✓ ONNX outputs shape: {onnx_outputs.shape}")
    print(f"✓ RKNN(FP) outputs shape: {rknn_fp_outputs.shape}")
    print(f"✓ RKNN(Quant) outputs shape: {rknn_quant_outputs.shape}")

    # 4. 计算误差
    print("=" * 60)
    print("计算误差指标")
    print("=" * 60)

    metrics_fp = calculate_metrics(onnx_outputs, rknn_fp_outputs)
    print_metrics(metrics_fp, "ONNX vs RKNN(无量化)")

    metrics_quant = calculate_metrics(onnx_outputs, rknn_quant_outputs)
    print_metrics(metrics_quant, "ONNX vs RKNN(量化) - 板端实际精度")

    metrics_rknn = calculate_metrics(rknn_fp_outputs, rknn_quant_outputs)
    print_metrics(metrics_rknn, "RKNN(无量化) vs RKNN(量化) - 纯量化误差")

    # 5. 逐关节误差
    print("=" * 60)
    print("关节级别误差分析")
    print("=" * 60)
    print("\n【ONNX vs RKNN(量化)】- 板端实际误差")
    print_per_joint_error(onnx_outputs, rknn_quant_outputs)

    # 6. 可视化
    print("生成可视化对比图...")
    visualize_comparison(onnx_outputs, rknn_fp_outputs, rknn_quant_outputs,
                         save_path=image_path)

    # 7. 保存结果
    os.makedirs(os.path.dirname(os.path.abspath(results_path)), exist_ok=True)
    np.savez(results_path,
             onnx_outputs=onnx_outputs,
             rknn_fp_outputs=rknn_fp_outputs,
             rknn_quant_outputs=rknn_quant_outputs,
             mae_fp=metrics_fp['mae'],
             mae_quant=metrics_quant['mae'],
             mae_rknn=metrics_rknn['mae'])
    print(f"\n✓ Results saved to: {results_path}")

    # 8. 总结
    print("=" * 60)
    print("精度对比总结")
    print("=" * 60)
    print(f"ONNX vs RKNN(无量化) MAE:      {metrics_fp['mae']:.6f}")
    print(f"ONNX vs RKNN(量化) MAE:        {metrics_quant['mae']:.6f}  <- 板端实际精度")
    print(f"RKNN(无量化) vs RKNN(量化) MAE: {metrics_rknn['mae']:.6f}  <- 量化引入误差")
    print("=" * 60)
    print("\n说明：")
    print("1. ONNX vs RKNN(无量化): 模拟器与原始模型的差异（应该很小）")
    print("2. ONNX vs RKNN(量化):   这是板端实际运行的精度")
    print("3. RKNN(无量化) vs RKNN(量化): 量化本身引入的误差")
    print("4. 如果量化误差过大，可以尝试：")
    print("   - 增加校准数据集的数量和多样性")
    print("   - 使用 quantized_algorithm='mmse' (更精确但更慢)")
    print("   - 调整 quantized_method='layer' (逐层量化)")
    print("=" * 60)

    return {
        'metrics_fp': metrics_fp,
        'metrics_quant': metrics_quant,
        'metrics_rknn': metrics_rknn,
    }


def build_rknn(onnx_path, input_name, target, quantize, dataset=None, verbose=True):
    """加载 ONNX 并构建 RKNN 模型，返回已 init_runtime 的 RKNN 实例。"""
    rknn = RKNN(verbose=verbose)
    rknn.config(target_platform=target)

    ret = rknn.load_onnx(
        model=onnx_path,
        inputs=[input_name],
        input_size_list=INPUT_SHAPE,
    )
    if ret != 0:
        print('!!! Load model failed!')
        exit(ret)

    ret = rknn.build(do_quantization=quantize, dataset=dataset)
    if ret != 0:
        print('!!! Build model failed!')
        exit(ret)

    ret = rknn.init_runtime()
    if ret != 0:
        print('!!! Init RKNN runtime failed!')
        exit(ret)

    return rknn


def main():
    args = parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.rknn)), exist_ok=True)
    results_path = os.path.join(
        os.path.dirname(os.path.abspath(args.rknn)), 'export_accuracy_results.npz')

    # --- 1. 构建 RKNN(无量化) 模型，用于拆分量化的影响 ---
    print("=" * 60)
    print("构建 RKNN(无量化) 模型用于精度对比")
    print("=" * 60)
    print('--> Building RKNN(FP) model')
    rknn_fp = build_rknn(args.onnx, args.input_name, args.target,
                         quantize=False, verbose=False)
    print('--> Building RKNN(FP) model done.')

    # --- 2. 构建 RKNN(量化) 模型，即板端实际运行版本 ---
    print("=" * 60)
    print("构建 RKNN(量化) 模型 - 板端实际运行版本")
    print("=" * 60)
    print('--> Building RKNN(Quantized) model')
    rknn_quant = build_rknn(args.onnx, args.input_name, args.target,
                            quantize=True, dataset=args.dataset, verbose=False)
    print('--> Building RKNN(Quantized) model done.')

    # --- 3. 精度对比测试 ---
    print("=" * 60)
    print("开始精度对比测试")
    print("=" * 60)

    # 随机测试数据（固定种子），理想情况下应替换为真实观测数据
    test_data = generate_test_data(num_samples=args.samples, obs_dim=270)

    # 加载 ONNX 模型用于对比
    onnx_session = load_onnx_model(args.onnx)

    compare_accuracy(rknn_fp, rknn_quant, onnx_session, test_data,
                     image_path=args.output, results_path=results_path)

    rknn_fp.release()

    # --- 4. 导出量化后的 RKNN 模型 ---
    print("=" * 60)
    print("导出 RKNN(量化) 模型")
    print("=" * 60)
    print('--> Exporting RKNN model')
    ret = rknn_quant.export_rknn(args.rknn)
    if ret != 0:
        print('!!! Export RKNN model failed!')
        exit(ret)
    print(f'--> Export RKNN model to {args.rknn} done.')

    rknn_quant.release()

    print("=" * 60)
    print("✓ 模型导出和精度测试完成！")
    print("=" * 60)
    print(f'导出的模型: {args.rknn}')
    print(f'精度报告:   {results_path}')
    print(f'可视化图:   {args.output}')
    print("=" * 60)


if __name__ == '__main__':
    main()
