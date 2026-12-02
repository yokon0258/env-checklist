#!/usr/bin/env bash
# 云主机最小实测：装环境 -> 合成数据自检 -> 真实数据跑 3 轮 -> 推算 50 轮成本
# 用法：
#   bash quicktest.sh /data/LEVIR-CD 3.55      # 有真实数据
#   bash quicktest.sh                          # 只做环境自检，不跑真实数据
set -euo pipefail

DATA_ROOT="${1:-}"
PRICE="${2:-3.55}"
EPOCHS=3

echo "================ 1/5 环境检查 ================"
python3 - <<'PY'
import sys
print("python:", sys.version.split()[0])
try:
    import torch
    print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
except ImportError:
    print("torch: 未安装")
PY

echo "================ 2/5 安装依赖（已装则跳过） ================"
python3 - <<'PY'
import subprocess, importlib.util
need = []
if importlib.util.find_spec("torch") is None:
    need.append("torch")
if importlib.util.find_spec("PIL") is None:
    need.append("Pillow")
import numpy as np
if tuple(int(x) for x in np.__version__.split(".")[:2]) >= (2, 0):
    import torch
    v = tuple(int(x) for x in torch.__version__.split(".")[:2])
    if v < (2, 4):
        need.append("numpy<2")
        print("检测到 numpy 2.x + 旧版 torch，自动降级 numpy")
if need:
    subprocess.check_call(["pip", "install", *need, "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"])
else:
    print("依赖齐全，无需安装")
PY

echo "================ 3/5 合成数据自检（约 1 分钟） ================"
python3 train.py --synthetic --epochs 1 --crop 64 --batch-size 4 --base 8 --out-dir runs/selfcheck

if [ -z "$DATA_ROOT" ]; then
  echo "未传数据路径，自检完成。正式实测请执行：bash quicktest.sh /data/LEVIR-CD $PRICE"
  exit 0
fi

echo "================ 4/5 真实数据训练 $EPOCHS 轮 ================"
python3 train.py --data-root "$DATA_ROOT" --epochs $EPOCHS --crop 256 \
  --batch-size 8 --base 32 --amp --workers 4 --out-dir runs/quicktest \
  --price-per-hour "$PRICE"

echo "================ 5/5 成本推算 ================"
python3 - <<PY
import json, re, pathlib
log = pathlib.Path("runs/quicktest/summary.json")
s = json.loads(log.read_text(encoding="utf-8"))
print("本次 ${EPOCHS} 轮实际用时: %.4f 小时" % s["hours"])
per_epoch = s["hours"] / ${EPOCHS}
print("单轮耗时: %.2f 分钟" % (per_epoch * 60))
print("推算 50 轮: %.2f 小时，按 $PRICE 元/时约 %.1f 元" % (per_epoch * 50, per_epoch * 50 * $PRICE))
print("验证集当前 F1: %.4f（仅 ${EPOCHS} 轮，非收敛指标，不要当最终结果引用）" % s["best_f1"])
PY

echo "完成后请立即回控制台【释放/销毁实例】，仅关机在腾讯云仍会计费。"
