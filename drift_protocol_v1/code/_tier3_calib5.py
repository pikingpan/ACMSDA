# -*- coding: utf-8 -*-
"""找出论文 Table 10 的 rho 列的确切口径（跨检查点相关）。

候选：
  A 逐种子 rho(d_xy_mean(t), r1_i2t(t)) 的均值          -> 已排除
  B 组均值轨迹上的 rho(mean_t d_xy, mean_t r1_i2t)
  C 逐种子 rho(d_xy_reliable_mean(t), r1_i2t(t)) 的均值
  D 组均值轨迹上的 rho(mean_t d_xy_reliable, mean_t r1_i2t)
  E 逐种子 rho(d_xy_last(t), r1_i2t(t)) 的均值
  F 组均值轨迹 rho(mean_t d_xy_last, mean_t r1_i2t)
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
PAPER_RHO = {"clean": 0.570, "noise70": -0.786, "imgn70": -0.175}


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def series(tag):
    d = json.load(open(os.path.join(ROOT, "results", f"trajectory_{tag}.json"),
                       encoding="utf-8"))
    tr = d["trajectory"]
    return {
        "d_xy_mean": [r["d_xy_mean"] for r in tr],
        "d_xy_reliable": [r["d_xy_reliable_mean"] for r in tr],
        "d_xy_last": [float(np.asarray(r["d_xy"], float)[-1]) for r in tr],
        "r1_i2t": [r["r1_i2t"] for r in tr],
        "self": [r["self_retrieval_last"] for r in tr],
    }


CAND = [
    ("A", "d_xy_mean", "r1_i2t", "seed-mean of Spearman"),
    ("B", "d_xy_mean", "r1_i2t", "group-mean traj, Spearman"),
    ("C", "d_xy_reliable", "r1_i2t", "seed-mean of Spearman"),
    ("D", "d_xy_reliable", "r1_i2t", "group-mean traj, Spearman"),
    ("E", "d_xy_last", "r1_i2t", "seed-mean of Spearman"),
    ("F", "d_xy_last", "r1_i2t", "group-mean traj, Spearman"),
    ("G", "d_xy_mean", "r1_i2t", "group-mean traj, Pearson"),
    ("H", "d_xy_mean", "self", "group-mean traj, Spearman"),
    ("I", "d_xy_mean", "self", "seed-mean of Spearman"),
]

print(f"{'id':3s} {'y':14s} {'z':8s} {'方式':26s} "
      f"{'clean':>8s} {'noise70':>8s} {'imgn70':>8s}  匹配")
for cid, yk, zk, how in CAND:
    out = {}
    for g, tags in GROUPS.items():
        S = [series(t) for t in tags]
        if how.startswith("group-mean"):
            fn = spearman if "Spearman" in how else pearson
            out[g] = fn(np.mean([s[yk] for s in S], 0),
                        np.mean([s[zk] for s in S], 0))
        else:
            out[g] = float(np.mean([spearman(s[yk], s[zk]) for s in S]))
    hit = all(abs(out[g] - PAPER_RHO[g]) < 0.02 for g in GROUPS)
    print(f"{cid:3s} {yk:14s} {zk:8s} {how:26s} "
          f"{out['clean']:8.3f} {out['noise70']:8.3f} {out['imgn70']:8.3f}  "
          f"{'<== 命中' if hit else ''}")
print(f"\n论文 Table 10 的 rho: clean={PAPER_RHO['clean']} "
      f"noise70={PAPER_RHO['noise70']} imgn70={PAPER_RHO['imgn70']}")
