# -*- coding: utf-8 -*-
"""重算 tab:depth 的两行（全层 / 门控层 2–11），用**全部已落地的种子**。

口径来源：`analyze_trajectory.summarize`（唯一来源，勿另写）。
质心 = 逐层剖面的层号加权平均：sum(l * p_l) / sum(p_l)。
门控行 = 只用层 2..11 重算同一件事（论文 tab:depth 的 caption 正是这么写的）。
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from analyze_trajectory import summarize  # noqa: E402

GATE = list(range(2, 12))


def com(prof, layers):
    p = np.array([prof[l] for l in layers], float)
    s = p.sum()
    if s <= 0:
        return float("nan")
    return float((np.array(layers, float) * p).sum() / s)


def main() -> int:
    runs = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "trajectory_*.json"))):
        if "summary" in os.path.basename(f):
            continue
        d = json.load(open(f, encoding="utf-8"))
        s = summarize(d)
        s["file"] = os.path.basename(f)
        runs.append(s)

    groups = [("clean", lambda r: r["noise"] == 0.0 and not r["shuffle_image"]),
              ("noise70", lambda r: abs(r["noise"] - 0.7) < 1e-9 and not r["shuffle_image"])]

    for name, pred in groups:
        rs = [r for r in runs if pred(r)]
        rs.sort(key=lambda r: r["seed"])
        print(f"\n=== {name}　n={len(rs)} seeds={[r['seed'] for r in rs]} ===")
        for tag, layers in (("all 12", list(range(12))), ("gated 2-11", GATE)):
            gx, gxx, gyy = [], [], []
            for r in rs:
                cx = com(r["dxy_end_per_layer"], layers)
                cxx = com(r["dxx_end_per_layer"], layers)
                cyy = com(r["dyy_end_per_layer"], layers)
                gx.append(cx); gxx.append(cxx); gyy.append(cyy)
            gx, gxx, gyy = np.array(gx), np.array(gxx), np.array(gyy)
            gap = gxx - gx
            print(f"  [{tag}]  DXY {gx.mean():.2f}±{gx.std(ddof=1):.2f}  "
                  f"DXX {gxx.mean():.2f}±{gxx.std(ddof=1):.2f}  "
                  f"DYY {gyy.mean():.2f}±{gyy.std(ddof=1):.2f}  "
                  f"gap {gap.mean():+.2f}±{gap.std(ddof=1):.2f}  "
                  f"({(gap>0).sum()}/{len(gap)} positive)")

    # 配对：同种子 noise70 - clean
    from scipy import stats as st
    cl = {r["seed"]: r for r in runs if r["noise"] == 0.0 and not r["shuffle_image"]}
    n7 = {r["seed"]: r for r in runs if abs(r["noise"] - 0.7) < 1e-9 and not r["shuffle_image"]}
    common = sorted(set(cl) & set(n7))
    a = [com(cl[s]["dxy_end_per_layer"], list(range(12))) for s in common]
    b = [com(n7[s]["dxy_end_per_layer"], list(range(12))) for s in common]
    d = np.array(b) - np.array(a)
    t, p = st.ttest_rel(b, a)
    sd = np.mean([np.std([com(cl[s]["dxy_end_per_layer"], list(range(12))) for s in common], ddof=1),
                  np.std([com(n7[s]["dxy_end_per_layer"], list(range(12))) for s in common], ddof=1)])
    print(f"\n=== 配对（同种子，n={len(common)}）===")
    print(f"  重心位移 = {d.mean():+.3f} ± {d.std(ddof=1):.3f} 层　t = {t:+.2f}　p = {p:.4f}　"
          f"符号 {''.join('+' if v > 0 else '-' for v in d)}　位移/种内波动 = {abs(d.mean())/sd:.1f}×")
    return 0


if __name__ == "__main__":
    sys.exit(main())
