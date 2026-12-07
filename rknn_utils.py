"""RKNN 转换与精度对比的公共工具函数。

被 `check_diff.py` 与 `convert_withcompare.py` 共用，提供：

* ONNX / RKNN 模型加载与推理封装
* 误差指标计算与打印（MAE / MSE / RMSE / 相对误差 / 余弦相似度）
* 测试数据生成

注意：本模块依赖 `rknn-toolkit2`，可在 x86 主机（Ubuntu + Python 3.8~3.10）
上以「模拟器（simulator）」模式运行，无需连接开发板。
"""

import os

import numpy as np
import onnxruntime as ort
from rknn.api import RKNN

# 观测向量维度：6 组 x 45 维 = 270
DEFAULT_OBS_DIM = 270

# 12 个关节的输出顺序（用于打印逐关节误差）
JOINT_NAMES = [
    'LF_hip', 'LF_thigh', 'LF_calf',
    'LB_hip', 'LB_thigh', 'LB_calf',
    'RF_hip', 'RF_thigh', 'RF_calf',
    'RB_hip', 'RB_thigh', 'RB_calf',
]


def generate_test_data(num_samples=10, obs_dim=DEFAULT_OBS_DIM):
    """生成用于对比的随机测试数据。

    Args:
        num_samples: 样本数量。
        obs_dim: 观测维度（默认 270）。

    Returns:
        np.ndarray，形状为 (num_samples, obs_dim)，dtype=float32。
    """
    np.random.seed(42)  # 固定随机种子，保证结果可复现
    test_data = np.random.randn(num_samples, obs_dim).astype(np.float32)
    print(f"✓ Generated {num_samples} test samples with shape: {test_data.shape}")
    return test_data


def load_onnx_model(onnx_path):
    """加载 ONNX 模型并打印其输入/输出信息。

    Args:
        onnx_path: ONNX 模型路径。

    Returns:
        onnxruntime.InferenceSession 实例。
    """
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    print(f"✓ ONNX model loaded: {onnx_path}")

    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    print(f"  Input: {input_meta.name}, Shape: {input_meta.shape}")
    print(f"  Output: {output_meta.name}, Shape: {output_meta.shape}")
    return session


def load_rknn_model(rknn_path):
    """加载已转换的 .rknn 模型并以模拟器模式初始化运行时。

    Args:
        rknn_path: RKNN 模型路径。

    Returns:
        已完成 `init_runtime()` 的 RKNN 实例。
    """
    if not os.path.exists(rknn_path):
        raise FileNotFoundError(f"RKNN model not found: {rknn_path}")

    rknn = RKNN(verbose=True)

    print(f"Loading RKNN model: {rknn_path}")
    ret = rknn.load_rknn(rknn_path)
    if ret != 0:
        raise RuntimeError(f"Failed to load RKNN model: {rknn_path}")

    print("Initializing RKNN runtime in simulator mode...")
    ret = rknn.init_runtime()
    if ret != 0:
        raise RuntimeError("Failed to initialize RKNN runtime")

    print(f"✓ RKNN model loaded: {rknn_path}")
    return rknn


def inference_onnx(session, input_data):
    """执行一次 ONNX 推理，返回第一个输出。"""
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: input_data})
    return output[0]


def inference_rknn(rknn, input_data):
    """执行一次 RKNN 推理，返回第一个输出。"""
    outputs = rknn.inference(inputs=[input_data])
    return outputs[0]


def calculate_metrics(onnx_outputs, rknn_outputs):
    """计算 ONNX 与 RKNN 输出之间的误差指标。

    Returns:
        dict，包含 mae / mse / rmse / max_abs_error / mean_rel_error /
        cosine_similarity 以及逐元素误差数组 abs_error、rel_error。
    """
    onnx_outputs = onnx_outputs.astype(np.float32)
    rknn_outputs = rknn_outputs.astype(np.float32)

    abs_error = np.abs(onnx_outputs - rknn_outputs)

    epsilon = 1e-8  # 避免除零
    rel_error = abs_error / (np.abs(onnx_outputs) + epsilon)

    mse = np.mean((onnx_outputs - rknn_outputs) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(abs_error)
    max_abs_error = np.max(abs_error)
    mean_rel_error = np.mean(rel_error) * 100  # 转为百分比

    cosine_sim = np.sum(onnx_outputs * rknn_outputs) / (
        np.linalg.norm(onnx_outputs) * np.linalg.norm(rknn_outputs) + epsilon
    )

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'max_abs_error': max_abs_error,
        'mean_rel_error': mean_rel_error,
        'cosine_similarity': cosine_sim,
        'abs_error': abs_error,
        'rel_error': rel_error,
    }


def print_metrics(metrics, title="误差分析结果"):
    """以表格形式打印误差指标。"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"平均绝对误差 (MAE):           {metrics['mae']:.6f}")
    print(f"均方误差 (MSE):               {metrics['mse']:.6f}")
    print(f"均方根误差 (RMSE):            {metrics['rmse']:.6f}")
    print(f"最大绝对误差:                 {metrics['max_abs_error']:.6f}")
    print(f"平均相对误差:                 {metrics['mean_rel_error']:.2f}%")
    print(f"余弦相似度:                   {metrics['cosine_similarity']:.6f}")
    print("=" * 60)


def print_per_joint_error(onnx_outputs, rknn_outputs, joint_names=None):
    """打印逐关节（逐输出维度）的平均/最大绝对误差。"""
    if joint_names is None:
        joint_names = JOINT_NAMES

    print("\n" + "=" * 60)
    print("每个关节的平均误差")
    print("=" * 60)
    print(f"{'关节名称':<15} {'平均绝对误差':<15} {'最大绝对误差':<15}")
    print("-" * 60)

    num_joints = min(len(joint_names), onnx_outputs.shape[1])
    for i in range(num_joints):
        joint_errors = np.abs(onnx_outputs[:, i] - rknn_outputs[:, i])
        mae = np.mean(joint_errors)
        max_error = np.max(joint_errors)
        joint_name = joint_names[i] if i < len(joint_names) else f'Joint_{i}'
        print(f"{joint_name:<15} {mae:<15.6f} {max_error:<15.6f}")

    print("=" * 60)
