# CIFAR-10 CNN

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Status](https://img.shields.io/badge/status-WIP-orange)

在 CIFAR-10 上从零实现并训练一个小型卷积神经网络，覆盖数据加载、模型定义、训练/验证/测试的完整流程，并在此基础上测量 batch size、DataLoader worker 数、自动混合精度（AMP）等因素对单卡训练吞吐的影响。

## 状态

开发中。当前已实现 GPU 环境自检脚本，训练流程正在搭建。进度见下方 [Roadmap](#roadmap)。

## 环境要求

- Python 3.10+
- PyTorch 2.x + torchvision（CUDA 构建）
- 一块 NVIDIA GPU

参考环境：RTX 5080 Laptop（16GB VRAM）/ Windows / CUDA 12.8。

## 安装

```bash
# 到 https://pytorch.org/get-started/locally/ 选择对应平台与 CUDA 版本
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

> **Blackwell（RTX 50 系）用户注意**：50 系为 `sm_120` 计算架构，需使用基于 **CUDA 12.8 及以上**构建的 PyTorch。较旧的 wheel 会在 GPU 运算时报 `no kernel image is available for execution` 或 `sm_120 not supported`。

安装后运行自检确认环境可用：

```bash
python sanity_check.py
```

预期输出包含 `CUDA available: True`、显卡名称，以及一段 100 步的训练计时。

## 使用

```bash
python sanity_check.py       # 验证 GPU 环境
python src/train.py          # 训练（开发中）
```

## 项目结构

```
cifar10-cnn/
├── sanity_check.py     # GPU 环境自检
├── src/                # 训练代码（开发中）
│   ├── data.py         #   CIFAR-10 数据加载与 DataLoader
│   ├── model.py        #   CNN 模型定义
│   ├── train.py        #   训练/验证/测试入口
│   └── config.py       #   超参数与随机种子
├── experiments/        # 性能对比实验记录
└── README.md
```

## Roadmap

- [x] GPU 环境自检脚本
- [ ] CIFAR-10 数据加载与 DataLoader
- [ ] 小型 CNN 与训练循环
- [ ] 验证/测试流程与可复现 baseline
- [ ] batch size / workers / AMP 的训练吞吐对比
- [ ] 结果整理与结论

## 结果

_（baseline 完成后补充：准确率、单 epoch 训练时间、显存占用。）_

## 数据集

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 是标准图像分类基准，包含 60000 张 32×32 彩色图，分属 10 类（飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车），其中 50000 张训练、10000 张测试。通过 `torchvision.datasets.CIFAR10` 自动下载（约 170MB）。每个训练 batch 的张量形状为 `[batch_size, 3, 32, 32]`。
