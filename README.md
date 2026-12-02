# cd-starter：最小可复现的变化检测训练包

Siamese UNet（FC-EF-diff 结构），只依赖 torch / numpy / Pillow，不需要 mmcv、mmsegmentation。
目标是在一台全新云主机上 5 分钟内跑通，再平滑切换到 LEVIR-CD 真实数据。

## 文件

| 文件 | 作用 |
|---|---|
| `model.py` | 孪生编码器 + 差值特征解码器，BCE+Dice 损失 |
| `dataset.py` | LEVIR-CD 目录读取、变化像素偏置采样、合成数据自检 |
| `train.py` | 训练循环、混合精度、F1/IoU 指标、断点续跑、成本核算 |
| `requirements.txt` | 三个依赖 |

## 快速开始

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 1 分钟自检，不需要任何数据
python train.py --synthetic --device cpu --epochs 2 --crop 64 --batch-size 4 --base 8

# 有 GPU 的机器
python train.py --synthetic --epochs 2 --crop 64 --batch-size 4 --base 8
```

看到 `[epoch ...] F1=...` 即环境正常。

## 真实数据

目录必须严格对应，三个子目录文件名一致：

```
LEVIR-CD/
  train/A/xxx.png  train/B/xxx.png  train/label/xxx.png
  val/A/xxx.png    val/B/xxx.png    val/label/xxx.png
```

```bash
python train.py --data-root /data/LEVIR-CD --epochs 50 --crop 256 \
    --batch-size 8 --base 32 --amp --workers 4 --price-per-hour 3.55
```

输出在 `--out-dir`（默认 `runs/exp1`）：`best.pt`（验证集 F1 最优）、`last.pt`（每轮覆盖）、`summary.json`（最佳 F1、耗时、按小时单价估算的花费）。

## 常用排障

| 现象 | 处理 |
|---|---|
| `Numpy is not available` | `pip install "numpy<2"`，或 torch 升到 2.4+ |
| `CUDA out of memory` | 依次降 batch-size、crop（256→192）、base（32→16），确认已加 `--amp` |
| 驱动/显卡不兼容，程序卡死 | 先用 `--device cpu` 验证流程，再处理 CUDA 版本 |
| 抢占式实例被回收 | `--resume runs/exp1/last.pt`，从上一轮继续，最佳 F1 不丢失 |
| A/B/label 文件名对不上 | 启动即报错并指出缺失文件，不会静默训练 |

## 已验证环境

- Windows + Python 3.9 + torch 1.13.1 + numpy 1.26.4：合成数据 CPU 自检、断点续跑通过（2026-12-02）。
- GPU 实测数据待补充：实例型号、单轮耗时、50 轮总耗时、验证集 F1/IoU、实际花费。

> 注意：合成数据只用于验证环境与代码流程，其指标没有学术意义，不要写进论文或报告。
