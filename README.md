# MindSpore Koopman Autoencoder Reproduction

本项目基于论文 **Deep learning for universal linear embeddings of nonlinear dynamics** 的开源代码，完成了从 TensorFlow 1.x 到 MindSpore 的迁移，并补充了 Lorenz 混沌系统上的长期预测评估流程。

原论文链接：<https://www.nature.com/articles/s41467-018-07210-0>

课程复现要求为：

> Koopman 自编码器利用深度学习近似 Koopman 算子，将非线性动力系统嵌入到线性空间中。在 Koopman 理论框架下，非线性系统在提升空间中可以用线性算子描述，这大大简化了系统的分析和预测。学生需实现 Koopman 自编码器并在混沌系统（如 Lorenz 吸引子）上评估其长期预测能力。

因此，本项目的主线实验是 **MindSpore 版 Koopman 自编码器 + Lorenz 吸引子长期预测评估**。原论文中的 DiscreteSpectrum、Pendulum 和 FluidFlow 实验保留为补充复现结果。

## 项目特点

- 使用 MindSpore 重写核心训练逻辑。
- 保留原项目的实验入口、数据格式和结果文件命名方式。
- 新增 Lorenz 混沌系统数据生成、训练和长期预测评估脚本。
- 输出长期预测误差曲线、坐标预测图和三维吸引子轨迹图。
- 支持在华为云 MindSpore 环境中直接训练。

## 环境要求

推荐环境：

- Python 3.7 或兼容版本
- MindSpore
- NumPy
- Matplotlib
- GPU、Ascend 或 CPU 环境均可运行，但训练建议使用 GPU 或 Ascend

说明：下面命令用于检查当前 Python、MindSpore 和 NumPy 是否可用。

```bash
# 查看 Python 版本
python --version

# 检查 MindSpore 是否安装成功
python -c "import mindspore as ms; print(ms.__version__)"

# 检查 NumPy 是否安装成功
python -c "import numpy as np; print(np.__version__)"
```

## 项目结构

说明：下面列出项目中最重要的文件和目录，便于快速定位训练、数据和评估脚本。

```text
# 核心网络结构，包含 encoder、Koopman 线性演化和 decoder
networkarch.py

# 训练主逻辑，包含损失函数、训练循环、模型保存
training.py

# 优化器、默认参数、数据读取和辅助函数
helperfns.py

# Lorenz 主实验，使用固定参数训练一个模型
LorenzExperimentBestParams.py

# Lorenz 随机实验入口
LorenzExperiment.py

# Lorenz 长期预测评估脚本
evaluate_lorenz_long_prediction.py

# 数据目录，包含原论文数据和新增 Lorenz 数据
data/

# Lorenz 训练输出目录
exp_lorenz_best/

# Lorenz 长期预测评估输出目录
postprocessing/lorenz_eval/

# 原论文补充实验输出目录
exp1/
exp1_best/
exp2_best/
exp3_best/
exp4_best/
```

## MindSpore 迁移说明

原始项目使用 TensorFlow 1.x 静态图。本项目已完成以下迁移：

- 将神经网络改写为 MindSpore `nn.Cell`。
- 使用 MindSpore `TrainOneStepCell` 进行自动求导和参数更新。
- 将模型 checkpoint 保存为 MindSpore `.ckpt`。
- 继续保存原项目兼容的 `.csv` 权重文件和 `.pkl` 参数文件。
- 保留原实验脚本的运行方式。
- 修复旧版 MindSpore 中 `ops.relu`、Tensor 索引和参数重名相关兼容问题。

当前训练默认使用：

```python
# 调试和兼容性优先，当前项目默认采用动态图模式
context.set_context(mode=context.PYNATIVE_MODE)
```

正式大规模训练时，理论上 `GRAPH_MODE` 可能更快，但当前代码包含较多 Python 循环、列表和动态逻辑，建议保持 `PYNATIVE_MODE`，除非已经完整验证所有实验脚本在 `GRAPH_MODE` 下可以稳定运行。

## 数据说明

项目包含两类数据：

- 原论文数据：DiscreteSpectrum、Pendulum、FluidFlowOnAttractor、FluidFlowBox。
- 新增 Lorenz 数据：用于课程要求的混沌系统长期预测评估。

Lorenz 数据由 `data/generate_lorenz.py` 生成，系统参数为：

- `sigma = 10`
- `rho = 28`
- `beta = 8 / 3`
- `dt = 0.01`

说明：如果 `data/` 中已经存在 Lorenz CSV 文件，可以不重新生成；如果需要重新生成数据，运行下面命令。

```bash
# 进入项目根目录
cd /home/ma-user/work/Koopman

# 重新生成 Lorenz 训练、验证、测试和长期测试数据
python data/generate_lorenz.py
```

生成的主要文件包括：

```text
# Lorenz 训练集
data/Lorenz_train1_x.csv

# Lorenz 验证集
data/Lorenz_val_x.csv

# Lorenz 测试集
data/Lorenz_test_x.csv

# Lorenz 长期预测测试集
data/Lorenz_long_test_x.csv

# Lorenz 归一化参数
data/Lorenz_normalization.npz
```

## 训练 Lorenz Koopman 自编码器

课程复现的核心训练脚本是 `LorenzExperimentBestParams.py`。该脚本会训练一个固定结构的 Koopman 自编码器，并将结果保存到 `exp_lorenz_best/`。

说明：前台运行适合调试，可以直接看到日志。

```bash
# 在项目根目录执行 Lorenz 主实验
python LorenzExperimentBestParams.py
```

说明：后台运行适合华为云 Notebook 或服务器训练，日志会写入 `lorenz_best.log`。

```bash
# 后台训练 Lorenz Koopman 自编码器
nohup python LorenzExperimentBestParams.py > lorenz_best.log 2>&1 &

# 实时查看训练日志
tail -f lorenz_best.log
```

训练日志中常见输出含义：

```text
# 表示当前验证误差刷新了历史最好值，并保存了当前最优模型
New best val error ...

# 表示训练已经达到 5 分钟检查点
been5min reached ...

# 表示当前随机实验结束，并输出最小训练和验证误差
min train: ..., min val: ...
```

Lorenz 主实验的输出目录为：

```text
# Lorenz 训练结果目录
exp_lorenz_best/
```

其中重要文件包括：

```text
# 训练误差记录
*_error.csv

# MindSpore checkpoint
*_model.ckpt

# 原项目兼容的模型参数文件，长期预测评估会读取它
*_model.pkl

# encoder、decoder 和 omega 网络权重
WE*.csv
WD*.csv
WOR*.csv
WOC*.csv
bE*.csv
bD*.csv
bOR*.csv
bOC*.csv
```

## Lorenz 长期预测评估

训练完成后，使用 `evaluate_lorenz_long_prediction.py` 对长期预测能力进行评估。该脚本会读取训练好的 Koopman 模型，从 Lorenz 长期测试集的初始状态开始滚动预测，并计算每个时间步的 MSE 和相对 L2 误差。

说明：下面命令会自动选择 `exp_lorenz_best/` 中验证误差最小的模型，并评估 500 步长期预测。

```bash
# 使用最优 Lorenz 模型评估 500 步长期预测
python evaluate_lorenz_long_prediction.py --model-glob "exp_lorenz_best/Lorenz*_model.pkl" --steps 500
```

说明：如果需要指定某一个模型文件，可以使用 `--model` 参数。

```bash
# 指定某个模型文件进行长期预测评估
python evaluate_lorenz_long_prediction.py --model "exp_lorenz_best/Lorenz_2026_06_11_15_54_48_756679_model.pkl" --steps 500
```

评估结果保存在：

```text
# Lorenz 长期预测评估输出目录
postprocessing/lorenz_eval/
```

主要输出文件：

```text
# 每个时间步的误差指标
lorenz_long_prediction_metrics.csv

# 总体评估摘要
lorenz_long_prediction_summary.txt

# 长期预测相对误差曲线
lorenz_relative_error.png

# x、y、z 三个坐标的真实轨迹和预测轨迹对比
lorenz_coordinate_rollout.png

# 三维 Lorenz 吸引子真实轨迹和预测轨迹对比
lorenz_attractor_rollout.png
```

当前一次 Lorenz 评估结果为：

```text
# 评估模型
model=exp_lorenz_best/Lorenz_2026_06_11_15_54_48_756679_model.pkl

# 预测步数
steps=500

# 500 步平均 MSE
mean_mse=1.081552432426e+00

# 最后一步 MSE
final_mse=1.448973096412e+00

# 500 步平均相对 L2 误差
mean_relative_l2=1.101852799490e+00

# 最后一步相对 L2 误差
final_relative_l2=1.466970952462e+00

# 相对误差阈值
threshold=0.500000

# 平均相对误差首次超过阈值的时间
first_threshold_time=0.21
```

该结果说明模型能够完成 Lorenz 系统的短期滚动预测，但由于 Lorenz 系统具有混沌敏感性，长期预测误差会随时间快速增长。这一现象符合混沌系统长期预测任务的特点。

## 原论文补充实验

除 Lorenz 主实验外，项目保留了原论文四类实验入口。

说明：下面命令运行原论文离散谱系统实验。

```bash
# 使用固定参数训练 DiscreteSpectrumExample
python DiscreteSpectrumExampleExperimentBestParams.py
```

说明：下面命令运行原论文摆系统实验。

```bash
# 使用固定参数训练 Pendulum
python PendulumExperimentBestParams.py
```

说明：下面命令运行原论文流体吸引子实验。

```bash
# 使用固定参数训练 FluidFlowOnAttractor
python FluidFlowOnAttractorExperimentBestParams.py
```

说明：下面命令运行原论文方腔流体实验。

```bash
# 使用固定参数训练 FluidFlowBox
python FluidFlowBoxExperimentBestParams.py
```

这些脚本中部分仍包含多次随机实验循环。若脚本包含：

```python
# 最多执行 200 组随机实验，实际复现时通常不需要全部跑完
for count in range(200):
    training.main_exp(copy.deepcopy(params))
```

则表示最多尝试 200 组随机初始化或超参数组合。课程复现不需要等待全部 200 轮结束，可以在获得稳定结果后手动停止。

## 当前补充实验结果

DiscreteSpectrum 实验曾达到：

```text
# DiscreteSpectrum 最优结果
min train=0.000000104093
min val=0.000000127014
```

该结果与论文 Table 1 中 Discrete spectrum validation error `1.4e-7` 处于同一数量级。

FluidFlowBox 补充实验共观察到 13 组随机初始化结果，其中较优结果为：

```text
# FluidFlowBox 最优验证误差
group 4: train=0.013757, val=0.013677

# FluidFlowBox 次优验证误差
group 8: train=0.014868, val=0.013865
```

部分后续实验出现 `nan`，说明该实验在当前训练预算和环境下存在数值不稳定。因此本项目不继续扩大 FluidFlowBox 随机搜索，而将主要分析集中在课程要求的 Lorenz 混沌系统长期预测任务上。

## 结果文件分析

训练误差文件 `*_error.csv` 每一行对应一次记录，常见列含义如下：

```text
# 第 0 列：训练总误差
0 train loss

# 第 1 列：验证总误差
1 validation loss

# 第 2 列：带正则项的训练误差
2 regularized train loss

# 第 3 列：带正则项的验证误差
3 regularized validation loss

# 第 4 列：训练重构误差
4 train reconstruction loss

# 第 5 列：验证重构误差
5 validation reconstruction loss

# 第 6 列：训练预测误差
6 train prediction loss

# 第 7 列：验证预测误差
7 validation prediction loss

# 第 8 列：训练线性演化误差
8 train linearity loss

# 第 9 列：验证线性演化误差
9 validation linearity loss

# 第 10 到 15 列：Linf、L1、L2 等正则或辅助误差
10-15 regularization and auxiliary losses
```

说明：下面命令可以查看 Lorenz 训练误差文件的前几行。

```bash
# 查看 Lorenz error.csv 的前 5 行
head -n 5 exp_lorenz_best/*_error.csv
```

说明：下面命令可以查看 Lorenz 长期预测评估摘要。

```bash
# 查看长期预测总体指标
cat postprocessing/lorenz_eval/lorenz_long_prediction_summary.txt
```

说明：下面命令可以查看长期预测逐时间步指标的前几行。

```bash
# 查看长期预测逐时间步误差
head -n 5 postprocessing/lorenz_eval/lorenz_long_prediction_metrics.csv
```

## 后台训练管理

在华为云或远程服务器上训练时，建议使用 `nohup` 后台运行。

说明：下面命令用于查看 Lorenz 训练进程是否仍在运行。

```bash
# 查找 Lorenz 训练进程
ps -ef | grep LorenzExperimentBestParams.py | grep -v grep
```

说明：下面命令用于查看 GPU 是否空闲。

```bash
# 查看 GPU 显存和计算占用
nvidia-smi
```

说明：下面命令用于停止某个训练进程。

```bash
# 将 <PID> 替换为 ps 命令查到的进程号
kill <PID>
```

说明：下面命令用于实时查看日志末尾。

```bash
# 实时查看 Lorenz 后台训练日志
tail -f lorenz_best.log
```

## Git 提交建议

`.gitignore` 默认忽略实验输出目录、`.ckpt` 和 `.pkl` 文件，以避免提交过大的模型文件。

建议提交：

- 源代码
- 数据生成脚本
- 小型 CSV 数据
- Lorenz 评估图
- Lorenz 评估摘要
- 必要日志

不建议提交：

- 大型 checkpoint
- 大量随机实验输出
- 临时缓存文件

说明：下面命令用于查看当前 Git 修改状态。

```bash
# 查看未提交的文件
git status
```

说明：下面命令用于提交 Lorenz 评估输出。

```bash
# 添加 Lorenz 长期预测评估结果
git add postprocessing/lorenz_eval lorenz_best.log

# 提交评估结果
git commit -m "Add Lorenz long prediction evaluation results"
```

说明：如果确实需要提交被 `.gitignore` 忽略的实验目录，可以使用 `-f` 强制添加。

```bash
# 强制添加 Lorenz 训练输出目录
git add -f exp_lorenz_best

# 提交训练输出目录
git commit -m "Add Lorenz trained model outputs"
```

## Citation
说明：下面是原论文的 BibTeX 引用信息。

```bibtex
@article{lusch2018deep,
  title={Deep learning for universal linear embeddings of nonlinear dynamics},
  author={Lusch, Bethany and Kutz, J Nathan and Brunton, Steven L},
  journal={Nature Communications},
  volume={9},
  number={1},
  pages={4950},
  year={2018},
  publisher={Nature Publishing Group},
  doi={10.1038/s41467-018-07210-0}
}
```
