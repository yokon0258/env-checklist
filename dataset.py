"""LEVIR-CD 风格数据集读取。

目录结构（A/B/label 三个子目录文件名必须一一对应）：
    data_root/
        train/A/*.png  train/B/*.png  train/label/*.png
        val/A/*.png    val/B/*.png    val/label/*.png

两个实用设计：
1. 变化像素偏置采样：训练时 50% 概率把裁剪框中心落在变化像元上，
   缓解变化检测里极端的正负样本不均衡（全图变化像元通常不到 5%）。
2. --synthetic 自检模式：不读任何真实数据，直接生成合成样本，
   用来在云主机上 1 分钟验证环境是否装通。
"""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _to_tensor(img):
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


class ChangeDataset(Dataset):
    def __init__(self, root, split="train", crop=256, augment=True, change_bias=0.5):
        self.dir = os.path.join(root, split)
        self.crop = crop
        self.augment = augment and split == "train"
        self.change_bias = change_bias if split == "train" else 0.0
        self.names = sorted(os.listdir(os.path.join(self.dir, "A")))
        if not self.names:
            raise FileNotFoundError(f"空目录: {os.path.join(self.dir, 'A')}")
        for name in self.names:
            for sub in ("B", "label"):
                if not os.path.exists(os.path.join(self.dir, sub, name)):
                    raise FileNotFoundError(f"{sub} 缺少与 A 对应的文件: {name}")

    def __len__(self):
        return len(self.names)

    def _read(self, sub, name):
        return Image.open(os.path.join(self.dir, sub, name)).convert("RGB")

    def _crop_box(self, label):
        h, w = label.shape
        c = min(self.crop, h, w)
        if c == h and c == w:
            return 0, 0, c
        if self.change_bias > 0 and random.random() < self.change_bias:
            ys, xs = np.nonzero(label > 127)
            if len(ys):
                i = random.randrange(len(ys))
                top = int(np.clip(ys[i] - c // 2, 0, h - c))
                left = int(np.clip(xs[i] - c // 2, 0, w - c))
                return top, left, c
        return random.randint(0, h - c), random.randint(0, w - c), c

    def __getitem__(self, idx):
        name = self.names[idx]
        a, b = self._read("A", name), self._read("B", name)
        lab = self._read("label", name).convert("L")
        a_np, b_np, l_np = np.array(a), np.array(b), np.array(lab)

        top, left, c = self._crop_box(l_np)
        a_np = a_np[top:top + c, left:left + c]
        b_np = b_np[top:top + c, left:left + c]
        l_np = l_np[top:top + c, left:left + c]

        if self.augment:
            if random.random() < 0.5:
                a_np, b_np, l_np = a_np[:, ::-1], b_np[:, ::-1], l_np[:, ::-1]
            if random.random() < 0.5:
                a_np, b_np, l_np = a_np[::-1], b_np[::-1], l_np[::-1]
            if random.random() < 0.5:
                a_np = np.rot90(a_np).copy()
                b_np = np.rot90(b_np).copy()
                l_np = np.rot90(l_np).copy()

        label = torch.from_numpy((np.ascontiguousarray(l_np) > 127).astype(np.float32))
        return _to_tensor(np.ascontiguousarray(a_np)), _to_tensor(np.ascontiguousarray(b_np)), label


class SyntheticChangeDataset(Dataset):
    """合成数据：随机色块作为建筑，B 期新增/删除若干色块即变化标签。"""

    def __init__(self, n=16, size=64, augment=False):
        self.n, self.size = n, size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(idx)
        s = self.size
        a = rng.uniform(0.35, 0.65, (s, s, 3)).astype(np.float32)
        b = a.copy()
        lab = np.zeros((s, s), dtype=np.float32)
        for _ in range(6):
            h, w = rng.integers(6, s // 3, 2)
            y, x = int(rng.integers(0, s - h)), int(rng.integers(0, s - w))
            color = rng.uniform(0, 1, 3).astype(np.float32)
            a[y:y + h, x:x + w] = color
            b[y:y + h, x:x + w] = color
        for _ in range(3):
            h, w = rng.integers(5, s // 4, 2)
            y, x = int(rng.integers(0, s - h)), int(rng.integers(0, s - w))
            b[y:y + h, x:x + w] = rng.uniform(0, 1, 3).astype(np.float32)
            lab[y:y + h, x:x + w] = 1.0
        a8 = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        b8 = (np.clip(b, 0, 1) * 255).astype(np.uint8)
        return _to_tensor(a8), _to_tensor(b8), torch.from_numpy(lab)
