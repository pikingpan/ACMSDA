# -*- coding: utf-8 -*-
"""固化论文 Table 10 的四列口径，并输出可直接落笔记的核对表。

口径（经 _tier3_calib3/4/5 逐候选比对确认）：
  final D_XY    = 组内各种子末检查点 d_xy_reliable_mean 的算术均值
                  （d_xy_reliable_mean = 自检索率 > thr 的那些层的 d_xy 均值）
  final i2t R@1 = 组内各种子末检查点 r1_i2t 的算术均值
  min i2t R@1   = 组内各种子「轨迹上 r1_i2t 最小值」的算术均值
  rho(D_XY,R@1) = 先对 d_xy_reliable_mean(t) 与 r1_i2t(t) 做组内各种子的
                  逐检查点算术均值（得到组均值轨迹），再在组均值轨迹上算
                  跨检查点 Spearman
"""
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
    ra = np.argsort(np.argsort(np.asarray(a, float))).astype(float)
    rb = np.argsort(np.argsort(np.asarray(b, float))).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def load(tag):
    p = os.path.join(ROOT, "results", f"trajectory_{tag}.json")
    return json.load(open(p, encoding="utf-8"))["trajectory"]


def convention(tags):
    """返回 (final DXY, final R@1, min R@1, rho)，全部按上表口径。"""
    dxy_t, r1_t = [], []
    fin_dxy, fin_r1, min_r1 = [], [], []
    for t in tags:
        tr = load(t)
        dxy_t.append([r["d_xy_reliable_mean"] for r in tr])
        r1_t.append([r["r1_i2t"] for r in tr])
        fin_dxy.append(dxy_t[-1][-1]); fin_r1.append(r1_t[-1][-1])
        min_r1.append(min(r1_t[-1]))
    return (float(np.mean(fin_dxy)), float(np.mean(fin_r1)),
            float(np.mean(min_r1)), spearman(np.mean(dxy_t, 0), np.mean(r1_t, 0)))


print(f"{'组':8s} " + " ".join(f"{h:>16s}" for h in
      ("final D_XY", "final R@1", "min R@1", "rho")))
print(f"{'':8s} " + " ".join(f"{'论文/复现':>16s}" for _ in range(4)))
ok_all = True
for g, tags in GROUPS.items():
    got = convention(tags)
    cells = []
    for i in range(4):
        m = "OK" if abs(got[i] - PAPER[g][i]) < 0.002 else "!!"
        ok_all &= (m == "OK")
        cells.append(f"{PAPER[g][i]:7.4f}/{got[i]:6.4f}{m}")
    print(f"{g:8s} " + " ".join(f"{c:>16s}" for c in cells))
print(f"\n全部四列在 3 个组上复现: {ok_all}")
