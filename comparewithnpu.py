"""用一条真实观测对比 ONNX 与 RKNN(仿真, FP16) 的输出。

用途：在 x86 主机上快速验证「ONNX -> RKNN」转换后的数学逻辑是否正确，
不依赖开发板，也不依赖已导出的 .rknn 文件（脚本内部现场 build）。

输入：
    obs.txt   一条 270 维观测向量（空白/换行分隔的浮点数）

用法：
    python comparewithnpu.py --obs obs.txt
    python comparewithnpu.py --obs obs.txt \
        --onnx ../onnx_converter/exported/onnx_model.onnx --target rk3588
"""

import argparse
import os

import numpy as np
import onnxruntime as ort
from rknn.api import RKNN

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_ONNX_MODEL = os.path.normpath(
    os.path.join(HERE, '..', 'onnx_converter', 'exported', 'onnx_model.onnx')
)
DEFAULT_OBS_FILE = os.path.join(HERE, 'obs.txt')
DEFAULT_TARGET = 'rk3588'

INPUT_NAME = 'obs_history'
INPUT_SHAPE = [[1, 270]]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare ONNX and RKNN (simulator) outputs for a single observation.')
    parser.add_argument('--obs', default=DEFAULT_OBS_FILE,
                        help='观测向量文本文件（270 个浮点数）')
    parser.add_argument('--onnx', default=DEFAULT_ONNX_MODEL,
                        help='ONNX 模型路径')
    parser.add_argument('--target', default=DEFAULT_TARGET,
                        help='目标平台，例如 rk3588')
    parser.add_argument('--input-name', default=INPUT_NAME,
                        help='模型输入节点名称')
    parser.add_argument('--tol', type=float, default=0.005,
                        help='判定通过的最大绝对误差阈值（默认 0.005）')
    return parser.parse_args()


def load_obs_from_txt(txt_path):
    """读取一条 270 维观测向量，返回形状 (1, 270) 的 float32 数组。"""
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"找不到输入文件: {txt_path}")

    try:
        with open(txt_path, 'r') as f:
            content = f.read()
            data = [float(x) for x in content.split()]
        np_data = np.array(data, dtype=np.float32).reshape(1, -1)
        if np_data.size != 270:
            print(f"⚠️  数据长度 {np_data.size}，期望 270")
        return np_data
    except Exception as e:
        raise RuntimeError(f"读取文件失败: {e}")


def run_onnx_inference(onnx_path, input_data):
    """执行 ONNX 推理。"""
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"找不到 ONNX: {onnx_path}")

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: input_data})[0]


def run_rknn_build_and_sim(onnx_path, input_data, target=DEFAULT_TARGET,
                           input_name=INPUT_NAME):
    """现场 build RKNN(无量化) 模型并在模拟器上推理。"""
    print("正在配置 RKNN 模拟器...")
    rknn = RKNN(verbose=False)

    # 1. 配置
    rknn.config(target_platform=target)

    # 2. 加载 ONNX（强制指定输入节点名和形状，固定 batch=1）
    print("加载 ONNX 模型中 (强制 Batch=1)...")
    ret = rknn.load_onnx(
        model=onnx_path,
        inputs=[input_name],
        input_size_list=INPUT_SHAPE,
    )
    if ret != 0:
        print("❌ load_onnx 失败！尝试自动获取节点名...")
        ret = rknn.load_onnx(model=onnx_path, input_size_list=INPUT_SHAPE)
        if ret != 0:
            raise RuntimeError(
                f"ONNX 加载失败，请检查 --input-name 是否为 {input_name}")

    # 3. 构建模型（FP16 精度，不量化）
    print("构建 RKNN 模型 (FP16 mode)...")
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError("RKNN 构建失败")

    # 4. 初始化模拟器运行时
    print("初始化模拟器环境...")
    ret = rknn.init_runtime()
    if ret != 0:
        raise RuntimeError("模拟器初始化失败")

    # 5. 推理
    print("执行推理...")
    outputs = rknn.inference(inputs=[input_data])
    rknn.release()
    return outputs[0]


def main():
    args = parse_args()

    try:
        input_data = load_obs_from_txt(args.obs)

        print("=== 1. 运行 ONNX 基准 ===")
        onnx_res = run_onnx_inference(args.onnx, input_data).flatten()

        print("=== 2. 运行 RKNN 仿真 (FP16) ===")
        rknn_res = run_rknn_build_and_sim(
            args.onnx, input_data,
            target=args.target, input_name=args.input_name).flatten()

        print("=== 3. 结果对比 ===")
        print(f"{'Index':<6} | {'ONNX Output':<18} | {'RKNN Output':<18} | {'Diff':<12}")
        print("-" * 65)

        # 只打印前 12 个输出（假设是关节控制信号）
        for i in range(min(len(onnx_res), 12)):
            diff = abs(onnx_res[i] - rknn_res[i])
            print(f"{i:<6} | {onnx_res[i]:<18.8f} | {rknn_res[i]:<18.8f} | {diff:<12.8f}")

        full_max_diff = np.max(np.abs(onnx_res - rknn_res))

        print("-" * 65)
        print(f"整体最大绝对误差: {full_max_diff:.8f}")

        if full_max_diff < args.tol:
            print("✅ [验证通过] 模型转换逻辑正常！")
            print("说明 RKNN 模型内部数学逻辑正确；")
            print("若板端结果异常，请重点排查 C++ 侧的数据搬运（输入输出 shape/dtype/顺序）。")
        else:
            print("❌ [验证失败] 仿真结果误差过大，可能是模型算子精度不足。")

    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
