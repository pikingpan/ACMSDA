# -*- coding: utf-8 -*-
"""核对论文 Table 10 的 rho 列：它应是「跨检查点的 rho(D_XY(t), R@1(t))」，
而不是我的 _tier3_table.json 里的「逐层 rho(d_xx, d_xy)」。"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = {
    "clean":  ["clean", "clean_s20260927", "clean_s20260928",
               "clean_s20260929", "clean_s20260930"],
    "noise70": ["noise70", "noise70_s20260927", "noise70_s20260928",
                "noise70_s20260929", "noise70_s20260930"],
    "imgn70": ["imgn70", "imgn70_s20260927", "imgn70_s20260928"],
}
PAPER_RHO = {"clean": 0.570, "noise70": -0.786, "imgn70": -0.175}


def spearman(a, b):
    a = np.argsort(np.argsort(np.asarray(a, float))).astype(float)
    b = np.argsort(np.argsort(np.asarray(b, float))).astype(float)
    a -= a.mean(); b -= b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


print(f"{'组':8s} {'论文rho':>9s} {'跨检查点rho均值':>16s}  逐种子")
for g, tags in GROUPS.items():
    vals = []
    for t in tags:
        d = json.load(open(os.path.join(ROOT, "results", f"trajectory_{t}.json"),
                           encoding="utf-8"))
        tr = d["trajectory"]
        xy = [r["d_xy_mean"] for r in tr]
        r1 = [r["r1_i2t"] for r in tr]
        vals.append(spearman(xy, r1))
    print(f"{g:8s} {PAPER_RHO[g]:9.3f} {np.mean(vals):16.3f}  "
          f"{[round(v, 3) for v in vals]}")
print("\n注：Table 10 的 rho 是「跨检查点 D_XY(t) 与 R@1(t) 的相关」；"
      "本表 mean 与论文值一致即口径确认。")
