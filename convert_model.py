"""ONNX -> RKNN 基础转换脚本（默认不做量化）。

用法示例：
    # 使用默认路径（../../onnx_converter/exported/onnx_model.onnx）转换
    python convert_model.py

    # 指定模型路径，并开启 INT8 量化
    python convert_model.py --onnx ../onnx_converter/exported/onnx_model.onnx \
        --output ./exported/rknn_model_quant.rknn --quantize

说明：
    * 输入节点名默认 `obs_history`，输入形状固定为 [1, 270]（batch=1）。
      若模型输入名不同，请用 `--input-name` 指定，否则 load_onnx 会失败。
    * rknn-toolkit2 1.5.x 的 `config()` 不支持配置输入形状，
      因此输入形状必须通过 `load_onnx(input_size_list=...)` 固定。
"""

import argparse
import os

from rknn.api import RKNN

HERE = os.path.dirname(os.path.abspath(__file__))

# --- 默认参数 ---
DEFAULT_ONNX_MODEL = os.path.normpath(
    os.path.join(HERE, '..', 'onnx_converter', 'exported', 'onnx_model.onnx')
)
DEFAULT_RKNN_MODEL = os.path.join(HERE, 'exported', 'rknn_model_ex.rknn')
DEFAULT_DATASET = os.path.join(HERE, 'dataset.txt')
DEFAULT_TARGET = 'rk3588'

# 输入节点名与固定输入形状（batch=1, obs=270）
INPUT_NAME = 'obs_history'
INPUT_SHAPE = [[1, 270]]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert an ONNX model to RKNN (rknn-toolkit2).')
    parser.add_argument('--onnx', default=DEFAULT_ONNX_MODEL,
                        help='输入 ONNX 模型路径')
    parser.add_argument('--output', default=DEFAULT_RKNN_MODEL,
                        help='输出 .rknn 模型路径')
    parser.add_argument('--dataset', default=DEFAULT_DATASET,
                        help='量化校准数据集列表（dataset.txt）')
    parser.add_argument('--target', default=DEFAULT_TARGET,
                        help='目标平台，例如 rk3588')
    parser.add_argument('--quantize', action='store_true',
                        help='开启 INT8 量化（默认关闭）')
    parser.add_argument('--input-name', default=INPUT_NAME,
                        help='模型输入节点名称')
    return parser.parse_args()


def main():
    args = parse_args()

    # 确保输出目录存在
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # --- 1. 创建 RKNN 对象 ---
    rknn = RKNN(verbose=True)

    # --- 2. 配置模型参数 ---
    print('--> Config model')
    rknn.config(target_platform=args.target)
    print('--> Config model done.')

    # --- 3. 加载 ONNX 模型（在此固定输入形状）---
    print('--> Loading model')
    ret = rknn.load_onnx(
        model=args.onnx,
        inputs=[args.input_name],
        input_size_list=INPUT_SHAPE,
    )
    if ret != 0:
        print('!!! Load model failed!')
        exit(ret)
    print('--> Loading model done.')

    # --- 4. 构建模型 ---
    print('--> Building model')
    ret = rknn.build(do_quantization=args.quantize, dataset=args.dataset)
    if ret != 0:
        print('!!! Build model failed!')
        exit(ret)
    print('--> Building model done.')

    # --- 5. 导出 RKNN 模型 ---
    print('--> Exporting RKNN model')
    ret = rknn.export_rknn(args.output)
    if ret != 0:
        print('!!! Export RKNN model failed!')
        exit(ret)
    print(f'--> Export RKNN model to {args.output} done.')

    # --- 6. 释放 RKNN 对象 ---
    rknn.release()


if __name__ == '__main__':
    main()
