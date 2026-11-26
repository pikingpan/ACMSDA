"""
lambda_paired_test.py
=====================
全局 λ 的**配对**比较：λ=0 vs λ>0，按**模型种子**配对。

为什么必须配对
--------------
同一任务上种子的影响远大于 λ 的影响（锚点类准确率种子 SD ≈ 0.0072，
而 λ=0.1 的效应量同量级）。不配对的话，效应完全淹没在种子波动里。
配对后种子方差被消掉，检验的是"同一个种子下，加对齐项是否更好"。

严格配置过滤是必需的：Windows 的 glob 不区分大小写，
`m1_het_g*` 会把 2000 锚点集的旧结果（het_G3 等）一起捞进来。
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")

N_ANCHOR, EPOCHS, N_TRAIN = 5640, 6, 2400
# 噪声率也必须锁死：剂量-反应实验的 het_r06 / het_r095 的 λ 也是 0，
# 若不按噪声率过滤，它们会**覆盖** seed 20261002 的 λ=0 基线
# （实测：基线被 95% 噪声的那次顶掉，锚点类准确率从 0.1766 变成 0.1622）。
NOISE_MEAN = 0.4

METRICS = [
    ("val_cls", "验证 cls_acc", lambda m: m["val"]["cls_acc"]),
    ("anchor_cls", "锚点 类准确率", lambda m: m["anchor_bench"]["class_acc"]),
    ("anchor_r1", "锚点 i2t R@1", lambda m: m["anchor_bench"]["i2t_R@1"]),
]


def load_cells():
    cells = []
    for p in glob.glob(os.path.join(RESULT_DIR, "m1_het_*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        if (d.get("scheme") == "G" and d.get("amplitude", 0.0) == 0.0
                and d.get("condition") == "HET"
                and d.get("n_anchor") == N_ANCHOR
                and d.get("epochs") == EPOCHS
                and d.get("n_train") == N_TRAIN
                and abs(d.get("noise_mean", -1) - NOISE_MEAN) < 1e-9):
            cells.append(d)
    # 同一 (value, seed) 出现多份 ⇒ 说明过滤没锁死某个维度，直接报错而不是静默覆盖
    seen = {}
    for d in cells:
        k = (float(d["value"]), int(d["seed"]))
        if k in seen:
            raise SystemExit(
                f"配置冲突：value={k[0]:g} seed={k[1]} 同时来自 "
                f"{seen[k]} 与 {d['tag']}——过滤条件没有锁死所有区分维度")
        seen[k] = d["tag"]
    return cells


def main():
    cells = load_cells()
    if not cells:
        print("没有符合条件的单元格")
        return
    by_val = {}
    for d in cells:
        by_val.setdefault(float(d["value"]), {})[int(d["seed"])] = d
    vals = sorted(by_val)
    print("=" * 100)
    print(f"全局 λ 配对检验（严格配置：{N_ANCHOR} 锚点 / {N_TRAIN} 训练 / "
          f"{EPOCHS} epoch / HET / scheme=G）")
    print("=" * 100)
    print(f"\n各 λ 档的可用种子：")
    for v in vals:
        print(f"  λ={v:<6g} {len(by_val[v])} 个种子：{sorted(by_val[v])}")

    if 0.0 not in by_val:
        print("\n缺 λ=0 基线")
        return
    base = by_val[0.0]

    from scipy.stats import wilcoxon, binomtest, ttest_rel

    summary = {}
    for v in vals:
        if v == 0.0:
            continue
        seeds = sorted(set(base) & set(by_val[v]))
        if not seeds:
            print(f"\nλ={v:g}：与 λ=0 没有共同种子，跳过")
            continue
        print(f"\n{'=' * 100}")
        print(f"λ={v:g} vs λ=0　配对种子 n = {len(seeds)}：{seeds}")
        print("=" * 100)
        hdr = (f"  {'seed':>10}" + "".join(f"{n:>26}" for _, n, _ in METRICS))
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        diffs = {k: [] for k, _, _ in METRICS}
        for sd in seeds:
            b, t = base[sd], by_val[v][sd]
            row = f"  {sd:>10}"
            for k, n, fn in METRICS:
                dd = fn(t) - fn(b)
                diffs[k].append(dd)
                row += f"{fn(b):>10.4f}→{fn(t):<8.4f}{dd:>+8.4f}"
            print(row)
        print("  " + "-" * (len(hdr) - 2))
        summary[str(v)] = {}
        for k, n, fn in METRICS:
            a = np.array(diffs[k])
            n_pos = int((a > 0).sum())
            line = (f"  {n:<16} 配对均值 {a.mean():+.4f}  "
                    f"SD {a.std(ddof=1) if len(a) > 1 else float('nan'):.4f}  "
                    f"正值 {n_pos}/{len(a)}")
            if len(a) > 1 and np.any(a != 0):
                t, p_t = ttest_rel([fn(by_val[v][s]) for s in seeds],
                                   [fn(base[s]) for s in seeds])
                p_w = wilcoxon(a).pvalue
                p_s = binomtest(n_pos, len(a), 0.5,
                                alternative="greater").pvalue
                line += (f"  t={t:+.2f} p_t={p_t:.4f}"
                         f"  Wilcoxon p={p_w:.4f}  符号 p={p_s:.4f}")
                summary[str(v)][k] = {"mean": float(a.mean()),
                                      "sd": float(a.std(ddof=1)),
                                      "n_pos": n_pos, "n": len(a),
                                      "p_t": float(p_t), "p_w": float(p_w),
                                      "p_sign": float(p_s)}
            else:
                line += "  （差值全为 0，无法检验）"
                summary[str(v)][k] = {"mean": float(a.mean()),
                                      "n_pos": n_pos, "n": len(a)}
            print(line)

    # ---- 汇总判定 ----
    print(f"\n{'=' * 100}\n判定（事先判据：可达增益须显著超过种子噪声）\n{'=' * 100}")
    sd_floor = {}
    for k, n, fn in METRICS:
        v0 = np.array([fn(d) for d in base.values()])
        sd_floor[k] = float(v0.std(ddof=1))
        print(f"  {n:<16} λ=0 的种子 SD = {sd_floor[k]:.4f}")
    print()
    for v, res in summary.items():
        if not res:
            continue
        print(f"  λ={v}:")
        for k, n, fn in METRICS:
            if k not in res:
                continue
            r = res[k]
            if "p_t" not in r:
                continue
            vs = r["mean"] / sd_floor[k]
            verdict = ("**显著**" if r["p_t"] < 0.05 else "不显著")
            print(f"    {n:<16} Δ={r['mean']:+.4f}（{vs:+.2f}× 种子SD，"
                  f"{r['n_pos']}/{r['n']} 同向）p_t={r['p_t']:.4f} → {verdict}")

    q = os.path.join(RESULT_DIR, "lambda_paired_test.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump({"n_anchor": N_ANCHOR, "n_train": N_TRAIN, "epochs": EPOCHS,
                   "seed_sd_floor": sd_floor, "cells": summary}, f,
                  ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")


if __name__ == "__main__":
    main()
