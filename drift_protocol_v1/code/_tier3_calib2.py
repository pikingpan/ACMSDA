# -*- coding: utf-8 -*-
"""找出论文 Table 10 的 final DXY 对应 trajectory 末行的哪个字段。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = {"clean": 0.1261, "noise70": 0.2301, "imgn70": 0.2366}

for tag, tgt in TARGET.items():
    p = os.path.join(ROOT, "results", f"trajectory_{tag}.json")
    d = json.load(open(p, encoding="utf-8"))
    last = d["trajectory"][-1]
    print(f"\n=== {tag}  论文 Table 10 值 = {tgt}")
    for k, v in last.items():
        if isinstance(v, (int, float)):
            mark = "  <== 命中" if abs(float(v) - tgt) < 5e-5 else ""
            print(f"    {k:26s} {v}{mark}")
    # 备选口径
    import numpy as np
    xy = np.asarray(last["d_xy"], float)
    sr = np.asarray(last["self_retrieval"], float)
    thr = d["config"]["thr"]
    m = sr > thr
    print(f"    [算] d_xy.mean()                {xy.mean():.4f}")
    print(f"    [算] d_xy[-1]                   {xy[-1]:.4f}")
    print(f"    [算] d_xy[可解释层].mean()       {xy[m].mean():.4f}  (n={int(m.sum())})")
    print(f"    [算] d_xy[层>=6].mean()          {xy[6:].mean():.4f}")
    print(f"    [算] d_xy[可解释层] >=? 命中      "
          f"{'YES' if abs(xy[m].mean()-tgt) < 5e-5 else 'no'}")
    print(f"    thr={thr}  可解释层数={int(m.sum())}/{len(xy)}")
