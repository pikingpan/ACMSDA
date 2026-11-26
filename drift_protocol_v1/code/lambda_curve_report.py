"""
lambda_curve_report.py
======================
Stage 0：全局 λ 响应曲线，并据此判断"分配对齐强度"这个方向有没有空间。

为什么这是决策性的
------------------
若目标函数在 λ 上是平的（可达增益上限落在种子噪声内），那么 G vs L 的比较
无论跑多少种子都不可能显著——正确做法是停止，而不是加种子。

噪声地板怎么来
--------------
不需要额外实验：`het_big` 系列有 **5 个不同种子、同一配置**（λ=0）的结果，
它们之间的标准差就是这个任务上**直接实测的**种子噪声。
用它去比 λ>0 各点的增益，比任何理论估计都可靠。
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")

# λ=0 的多余种子（同一配置，只换种子）——噪声地板
BASE_TAGS = ["het_big", "het_big_s2", "het_big_s20261012",
             "het_big_s20261013", "het_big_s20261014"]

METRICS = [
    ("val_cls", "验证 cls_acc", lambda m: m["val"]["cls_acc"]),
    ("anchor_cls", "锚点 类准确率", lambda m: m["anchor_bench"]["class_acc"]),
    ("anchor_r1", "锚点 i2t R@1", lambda m: m["anchor_bench"]["i2t_R@1"]),
]


def load(tag):
    p = os.path.join(RESULT_DIR, f"m1_{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    # ---- λ=0 的多种子基线 → 噪声地板 ----
    base = [load(t) for t in BASE_TAGS]
    base = [b for b in base if b is not None]
    if not base:
        print("缺 λ=0 基线")
        return
    floor = {}
    print("=" * 100)
    print(f"Stage 0：全局 λ 响应曲线　（λ=0 基线来自 {len(base)} 个种子的实测）")
    print("=" * 100)
    print("\n[噪声地板] λ=0，仅换模型种子：")
    hdr = f"  {'tag':<22}{'seed':>10}" + "".join(
        f"{name:>16}" for _, name, _ in METRICS)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for b in base:
        print(f"  {b['tag']:<22}{b['seed']:>10}"
              + "".join(f"{fn(b):>16.4f}" for _, _, fn in METRICS))
    for key, name, fn in METRICS:
        v = np.array([fn(b) for b in base])
        floor[key] = {"mean": float(v.mean()),
                      "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                      "range": float(v.max() - v.min())}
        print(f"  → {name}: 均值 {v.mean():.4f}，种子 SD "
              f"{floor[key]['sd']:.4f}，跨种子极差 {floor[key]['range']:.4f}")

    # ---- λ>0 的曲线 ----
    # 必须严格过滤配置：Windows 的 glob **不区分大小写**，
    # `m1_het_g*.json` 会把旧的 `het_G3`（2000 锚点、另一套配置）一起捞进来，
    # 它的指标会污染曲线并制造假的"有空间"结论。
    N_ANCHOR, EPOCHS, N_TRAIN = 5640, 6, 2400

    def is_cell(d):
        return (d.get("scheme") == "G" and d.get("amplitude", 0.0) == 0.0
                and d.get("condition") == "HET"
                and d.get("n_anchor") == N_ANCHOR
                and d.get("epochs") == EPOCHS
                and d.get("n_train") == N_TRAIN)

    pts, skipped = [], []
    for p in glob.glob(os.path.join(RESULT_DIR, "m1_het_g*.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("value", 0) <= 0:
            continue                       # λ=0 由多种子基线承担
        (pts if is_cell(d) else skipped).append(d)
    if skipped:
        print("\n[已排除] 配置不符（防止跨配置比较）：")
        for d in skipped:
            print(f"  {d['tag']:<16} value={d['value']:g} "
                  f"n_anchor={d.get('n_anchor')} epochs={d.get('epochs')} "
                  f"n_train={d.get('n_train')} scheme={d.get('scheme')}")
    if not pts:
        print("\n还没有 λ>0 的点（通过配置过滤）。")
        return
    pts.sort(key=lambda d: d["value"])
    # 把 λ=0 也作为曲线的第一点（用同种子的那个，保证可比）
    zero = next((b for b in base if b["seed"] == pts[0]["seed"]), base[0])
    curve = [zero] + pts

    print(f"\n[响应曲线] 同种子 {curve[0]['seed']}，HET，CUB-5794 锚点：")
    hdr = (f"  {'λ':>7}{'锚点n':>7}{'训练n':>7}"
           + "".join(f"{name:>16}" for _, name, _ in METRICS)
           + f"{'λ逐层均值':>12}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for d in curve:
        lpl = d.get("lambda_per_layer")
        show = f"{lpl[0]:.4f}" if lpl else "—（旧结果）"
        print(f"  {d['value']:>7.3f}{d.get('n_anchor', 0):>7}"
              f"{d.get('n_train', 0):>7}"
              + "".join(f"{fn(d):>16.4f}" for _, _, fn in METRICS)
              + f"{show:>12}")

    # ---- 可达增益上限 vs 噪声地板 ----
    print(f"\n{'=' * 100}\n可达增益上限 vs 噪声地板\n{'=' * 100}")
    verdicts = {}
    for key, name, fn in METRICS:
        vals = np.array([fn(d) for d in curve])
        s0 = fn(curve[0])
        best_i = int(np.argmax(vals))
        ceiling = float(vals[best_i] - s0)
        sd = floor[key]["sd"]
        ratio = ceiling / sd if sd and sd > 0 else float("nan")
        verdicts[key] = {"s0": float(s0), "best_s": float(curve[best_i]["value"]),
                         "ceiling": ceiling, "seed_sd": sd, "ratio": ratio,
                         "curve": vals.tolist()}
        print(f"\n  {name}")
        print(f"    λ=0 处            {s0:.4f}")
        print(f"    曲线最优          {vals[best_i]:.4f}  @ λ={curve[best_i]['value']:g}")
        print(f"    **可达增益上限**  {ceiling:+.4f}")
        print(f"    种子噪声 SD       {sd:.4f}")
        print(f"    上限/噪声         {ratio:+.2f}×")
        if ratio > 2:
            v = "有空间：上限超过噪声 2 倍，值得投入 G vs L 对比"
        elif ratio > 1:
            v = "空间很窄：上限仅略高于噪声 ⇒ 需要很多种子，且增益注定很小"
        else:
            v = "**没有空间**：可达增益上限落在种子噪声内 ⇒ 停止，不加种子"
        print(f"    ⇒ {v}")
        verdicts[key]["verdict"] = v

    # ---- 平坦度 ----
    print(f"\n[平坦度] 曲线在 λ 上的波动（判断目标函数是否对 λ 敏感）")
    for key, name, fn in METRICS:
        vals = np.array([fn(d) for d in curve])
        print(f"  {name}: 全曲线极差 {vals.max() - vals.min():.4f}"
              f"（= {(vals.max() - vals.min()) / floor[key]['sd']:.2f}× 种子 SD）"
              f"  λ≥0.3 各点："
              + " ".join(f"{fn(d):.4f}" for d in curve if d["value"] >= 0.3))

    out = {"n_base_seeds": len(base), "floor": floor,
           "curve": [{"value": d["value"], "tag": d["tag"], "seed": d["seed"],
                      **{k: float(fn(d)) for k, _, fn in METRICS}}
                     for d in curve],
           "verdicts": verdicts}
    q = os.path.join(RESULT_DIR, "lambda_curve.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")


if __name__ == "__main__":
    main()
