"""生成 RKNN 量化校准数据集。

把汇总的观测数据 `raw_observations.npy`（形状 [N, 270]）拆分成 N 个单样本
`.npy` 文件，并生成 rknn.build() 需要的 `dataset.txt`（每行一个文件路径）。

输入：
    raw_observations.npy   由训练/推理端收集的观测数据，形状 (N, 270)

输出：
    observation_dataset/obs_XXXX.npy   单样本文件
    dataset.txt                        路径索引文件

用法：
    python create_dataset_rknn.py
    python create_dataset_rknn.py --raw raw_observations.npy \
        --out-dir ./observation_dataset --dataset-txt ./dataset.txt
"""

import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_RAW_DATA = os.path.join(HERE, 'raw_observations.npy')
DEFAULT_DATASET_DIR = os.path.join(HERE, 'observation_dataset')
DEFAULT_DATASET_TXT = os.path.join(HERE, 'dataset.txt')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Create the calibration dataset (dataset.txt + npy files) for RKNN quantization.')
    parser.add_argument('--raw', default=DEFAULT_RAW_DATA,
                        help='原始观测数据 .npy，形状 (N, 270)')
    parser.add_argument('--out-dir', default=DEFAULT_DATASET_DIR,
                        help='单样本 .npy 输出目录')
    parser.add_argument('--dataset-txt', default=DEFAULT_DATASET_TXT,
                        help='输出 dataset.txt 路径')
    return parser.parse_args()


def main():
    args = parse_args()

    print("Creating dataset for RKNN-Toolkit...")

    # 1. 确保样本目录存在
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Dataset directory: {args.out_dir}")

    # 2. 加载所有观测数据
    all_observations = np.load(args.raw)
    num_samples = all_observations.shape[0]
    print(f"Loaded {num_samples} samples from '{args.raw}'")

    # 3. 遍历每个样本，保存为独立文件并记录路径
    with open(args.dataset_txt, 'w') as f_txt:
        for i in range(num_samples):
            sample_vector = all_observations[i]

            sample_filename = f'obs_{i:04d}.npy'
            sample_filepath = os.path.join(args.out_dir, sample_filename)
            np.save(sample_filepath, sample_vector)

            f_txt.write(sample_filepath + '\n')

    print("-" * 30)
    print("Dataset creation complete!")
    print(f"  -> Individual sample files are saved in: '{args.out_dir}'")
    print(f"  -> The dataset index file is saved as: '{args.dataset_txt}'")
    print("You can now use this 'dataset.txt' for the rknn.build() function.")


if __name__ == '__main__':
    main()
