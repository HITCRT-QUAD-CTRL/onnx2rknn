# rknn_converter

把四足机器人策略网络（actor）从 **ONNX** 转换为 Rockchip **RKNN**（RK3588）模型，并提供 ONNX ↔ RKNN 精度校验工具。

| 输入节点 | 输入形状 | 输出 | 目标平台 |
| --- | --- | --- | --- |
| `obs_history` | `[1, 270]` | 12 维关节控制量 | `rk3588` |

所有脚本均可在 x86 Ubuntu 主机上以 **RKNN 模拟器**模式运行，无需连接开发板。

## 环境配置

**教程**：[野火 · RKNN Toolkit2 安装与介绍](https://doc.embedfire.com/linux/rk356x/Ai/zh/latest/lubancat_ai/env/toolkit2.html#toolkit2)

系统需为 **x86_64 Ubuntu**，Python 版本需与 wheel 的 `cpXX` 对应（1.5.x → 3.8~3.10，2.x → 3.10/3.11）。

```bash
# 1. 创建并激活 venv（用对应版本的 python3，例如 python3.10）
python3 -m venv .rknn-venv
source .rknn-venv/bin/activate

# 2. 安装 rknn-toolkit2（文件名按 Python 版本选择，见上方教程）
git clone https://github.com/airockchip/rknn-toolkit2 --depth 1
pip install -r rknn-toolkit2/packages/x86_64/requirements_cp310-1.5.2.txt
pip install rknn-toolkit2/packages/x86_64/rknn_toolkit2-1.5.2-cp310-cp310-linux_x86_64.whl

# 3. 安装本仓库其余依赖
pip install -r requirements.txt
```

验证：`python -c "from rknn.api import RKNN; RKNN()"` 能打印版本号即可。

> 本仓库脚本全部在**模拟器**下运行，不需要板卡、adb 或 rknn_server；只有连板做性能/精度评估时才需要。

## 使用方法

### 1. 只转换模型

```bash
python convert_model.py
# 输出: exported/rknn_model_ex.rknn
```

### 2. 转换 + 精度对比

```bash
python convert_withcompare.py
```

依次构建 RKNN(无量化) 与 RKNN(量化) 两个模型，用随机测试数据对比 ONNX / RKNN(FP) / RKNN(Quant) 的输出，打印 MAE、RMSE、余弦相似度与逐关节误差，生成 `export_comparison.png` 和 `exported/export_accuracy_results.npz`，最后导出量化模型。

### 3. 单条真实观测校验

```bash
python comparewithnpu.py --obs obs.txt
```

逐项打印 ONNX 与 RKNN(仿真) 的 12 维输出及差值，最大绝对误差 < `--tol`（默认 0.005）即判定转换正确。

### 4. 已导出模型的批量精度统计

```bash
python check_diff.py --samples 20 --no-viz
```

### 5. 生成量化校准数据集

```bash
python create_dataset_rknn.py
```

由 `raw_observations.npy`（形状 `[N, 270]`，训练/推理侧采集）生成 `observation_dataset/*.npy` 与 `dataset.txt`。校准样本越贴近真实分布，量化误差越小。

## 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--onnx` | `../onnx_converter/exported/onnx_model.onnx` | 输入 ONNX 模型 |
| `--output` / `--rknn` | `./exported/rknn_model_ex.rknn` | 输出 RKNN 模型 |
| `--dataset` | `./dataset.txt` | 量化校准列表 |
| `--target` | `rk3588` | 目标芯片平台 |
| `--input-name` | `obs_history` | 模型输入节点名 |
| `--quantize` | 关闭 | `convert_model.py` 是否开启 INT8 量化 |
| `--samples` | `10` | 测试样本数 |
| `--no-viz` | 关闭 | 不出图（无显示环境时使用） |

查看完整参数：`python <脚本名> --help`

## 精度指标

| 指标 | 含义 |
| --- | --- |
| MAE / RMSE | 整体误差水平；RMSE 对大误差更敏感 |
| max_abs_error | 最大单点绝对误差 |
| cosine_similarity | 输出向量方向一致性，越接近 1 策略行为越一致 |

* `ONNX vs RKNN(无量化)`：应极小，说明算子映射正确；
* `ONNX vs RKNN(量化)`：板端真实精度；
* `RKNN(无量化) vs RKNN(量化)`：纯量化误差，过大则改进校准集或改用 `quantized_algorithm='mmse'`。

![精度对比示例](docs/export_comparison.png)

## 常见问题

**`load_onnx` 找不到输入节点？** `--input-name` 必须与 ONNX 输入名一致（本项目为 `obs_history`）。

**板端输出完全不对？** 先跑 `comparewithnpu.py`：模拟器正常则问题在 C++ 侧的数据搬运（shape/dtype/输出顺序）。

**`dataset.txt` 格式？** 每行一个 `.npy` 文件路径，文件内容为单样本向量。

## 目录结构

```text
rknn_converter/
├── convert_model.py          # ONNX -> RKNN（默认不量化）
├── convert_withcompare.py    # 转换 + 三方精度对比
├── comparewithnpu.py         # 单条观测校验
├── check_diff.py             # 批量精度统计
├── create_dataset_rknn.py    # 生成量化校准数据集
├── rknn_utils.py             # 公共工具（推理封装、误差指标）
├── dataset.txt               # 校准文件索引
├── observation_dataset/      # 校准单样本 .npy
├── raw_observations.npy      # 原始观测数据 (N, 270)
├── obs.txt                   # 一条真实观测
├── docs/                     # 示例图
├── debug/                    # ONNX 调试中间文件
└── exported/                 # 输出的 .rknn 模型（git 忽略）
```
