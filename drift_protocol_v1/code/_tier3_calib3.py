# -*- coding: utf-8 -*-
"""Table 10 的口径还原：5 种子（clean/noise70）与 3 种子（imgn70）均值。"""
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
PAPER = {"clean": (0.1261, 0.593, 0.518, 0.570),
         "noise70": (0.2301, 0.531, 0.338, -0.786),
         "imgn70": (0.2366, 0.526, 0.351, -0.175)}


def spearman(a, b):
    a = np.argsort(np.argsort(np.asarray(a, float))).astype(float)
    b = np.argsort(np.argsort(np.asarray(b, float))).astype(float)
    a -= a.mean(); b -= b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


print(f"{'组':8s} {'n':>2s} {'论文DXY':>8s} {'last均值':>9s} {'rel均值':>9s} "
      f"{'mean均值':>9s} {'论文i2t':>8s} {'i2t均值':>8s} {'论文rho':>8s} {'rho均值':>8s}")
for g, tags in GROUPS.items():
    last, rel, mean, i2t, rho = [], [], [], [], []
    for t in tags:
        d = json.load(open(os.path.join(ROOT, "results", f"trajectory_{t}.json"),
                           encoding="utf-8"))
        r = d["trajectory"][-1]
        xy = np.asarray(r["d_xy"], float)
        last.append(xy[-1]); rel.append(r["d_xy_reliable_mean"])
        mean.append(xy.mean()); i2t.append(r["r1_i2t"])
        x = np.asarray(r["d_xx"], float)
        rho.append(spearman(x, xy))
    p = PAPER[g]
    print(f"{g:8s} {len(tags):2d} {p[0]:8.4f} {np.mean(last):9.4f} "
          f"{np.mean(rel):9.4f} {np.mean(mean):9.4f} {p[1]:8.3f} "
          f"{np.mean(i2t):8.3f} {p[3]:8.3f} {np.mean(rho):8.3f}")
    print(f"         逐种子 last={[round(v,4) for v in last]}")
    print(f"         逐种子 rel ={[round(v,4) for v in rel]}")
