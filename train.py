"""变化检测训练入口（CPU 也能跑自检）。

最小自检（无需数据，约 1 分钟）：
    python train.py --synthetic --epochs 1 --crop 64 --batch-size 4 --base 8

真实训练（LEVIR-CD）：
    python train.py --data-root /data/LEVIR-CD --epochs 50 --crop 256 \
        --batch-size 8 --base 32 --amp --workers 4 --price-per-hour 3.55

抢占式实例被回收后，从 last.pt 接着训：
    python train.py --data-root /data/LEVIR-CD --resume runs/exp1/last.pt
"""
import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from dataset import ChangeDataset, SyntheticChangeDataset
from model import SiameseUNet, bce_dice_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="")
    p.add_argument("--out-dir", default="runs/exp1")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", default="")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                   help="auto=有卡用卡；显存或驱动异常时用 cpu 先验证流程")
    p.add_argument("--price-per-hour", type=float, default=0.0, help="实例每小时价格，仅用于打印成本估算")
    return p.parse_args()


def build_loaders(a):
    if a.synthetic:
        train = SyntheticChangeDataset(n=max(16, a.batch_size * 4), size=a.crop)
        val = SyntheticChangeDataset(n=8, size=a.crop)
    else:
        train = ChangeDataset(a.data_root, "train", a.crop, augment=True)
        val = ChangeDataset(a.data_root, "val", a.crop, augment=False)
    kw = dict(batch_size=a.batch_size, num_workers=0 if a.synthetic else a.workers,
              pin_memory=torch.cuda.is_available())
    return (DataLoader(train, shuffle=True, drop_last=True, **kw),
            DataLoader(val, shuffle=False, **kw))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tp = fp = fn = tn = 0
    for a, b, lab in loader:
        a, b, lab = a.to(device), b.to(device), lab.to(device)
        pred = torch.sigmoid(model(a, b)) > 0.5
        truth = lab > 0.5
        tp += int((pred & truth).sum())
        fp += int((pred & ~truth).sum())
        fn += int((~pred & truth).sum())
        tn += int((~pred & ~truth).sum())
    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "f1": 2 * precision * recall / (precision + recall + eps),
        "iou": tp / (tp + fp + fn + eps),
        "precision": precision,
        "recall": recall,
        "oa": (tp + tn) / (tp + tn + fp + fn + eps),
    }


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 --device cuda，但当前环境检测不到可用 GPU")
    print(f"[env] torch={torch.__version__} device={device} "
          f"gpu={torch.cuda.get_device_name(0) if device == 'cuda' else 'none'}")

    train_loader, val_loader = build_loaders(args)
    model = SiameseUNet(base=args.base).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device == "cuda")

    start_epoch, best_f1 = 0, -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        sched.load_state_dict(ckpt["sched"])
        start_epoch, best_f1 = ckpt["epoch"] + 1, ckpt["best_f1"]
        print(f"[resume] 从第 {start_epoch} 轮继续，历史最佳 F1={best_f1:.4f}")

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running, nb = 0.0, 0
        for a, b, lab in train_loader:
            a, b, lab = a.to(device), b.to(device), lab.to(device)
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device == "cuda"):
                logits = model(a, b)
                loss = bce_dice_loss(logits, lab)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            running += float(loss.detach())
            nb += 1
        sched.step()
        metrics = evaluate(model, val_loader, device)
        is_best = metrics["f1"] > best_f1
        best_f1 = max(best_f1, metrics["f1"])
        state = {"model": model.state_dict(), "optim": optim.state_dict(),
                 "sched": sched.state_dict(), "epoch": epoch, "best_f1": best_f1,
                 "args": vars(args)}
        torch.save(state, os.path.join(args.out_dir, "last.pt"))
        if is_best:
            torch.save(state, os.path.join(args.out_dir, "best.pt"))
        print(f"[epoch {epoch + 1}/{args.epochs}] loss={running / max(nb, 1):.4f} "
              f"F1={metrics['f1']:.4f} IoU={metrics['iou']:.4f} "
              f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
              f"bestF1={best_f1:.4f} elapsed={time.time() - t0:.1f}s")

    hours = (time.time() - t0) / 3600
    summary = {"best_f1": best_f1, "hours": hours,
               "cost_yuan": round(hours * args.price_per_hour, 2) if args.price_per_hour else None}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[done] bestF1={best_f1:.4f} 用时 {hours:.3f} 小时"
          + (f"，按 {args.price_per_hour} 元/时估算花费 {summary['cost_yuan']} 元" if args.price_per_hour else ""))


if __name__ == "__main__":
    main()
