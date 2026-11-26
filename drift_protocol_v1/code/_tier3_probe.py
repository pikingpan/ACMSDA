# -*- coding: utf-8 -*-
"""T3 前置：核对 trajectory_feats 的 npz 结构与 IIMM 所需字段。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "data", "trajectory_feats")

for tag, step in (("clean", 0), ("clean", 656),
                  ("noise70", 0), ("noise70", 656),
                  ("fullft_n70", 656)):
    p = os.path.join(FEAT, f"{tag}_step{step:05d}.npz")
    if not os.path.exists(p):
        print(f"{tag} step{step}: 缺失")
        continue
    z = np.load(p)
    keys = sorted(z.files)
    L = len([k for k in keys if k.startswith("vis_")])
    v0, t0 = z["vis_0"], z["txt_0"]
    vL, tL = z[f"vis_{L-1}"], z[f"txt_{L-1}"]
    print(f"\n{tag} step{step}: {len(keys)} 个数组, L={L}, "
          f"{os.path.getsize(p)/1e6:.1f} MB")
    print(f"  vis_0 {v0.shape} {v0.dtype}  txt_0 {t0.shape} {t0.dtype}")
    print(f"  vis_{L-1} {vL.shape}  txt_{L-1} {tL.shape}")
    for nm in ("hvis_0", "htxt_0", f"hvis_{L-1}", f"htxt_{L-1}"):
        if nm in z.files:
            a = z[nm]
            print(f"  {nm:12s} {a.shape} {a.dtype}  |·| 中位 "
                  f"{np.median(np.linalg.norm(a, axis=1)):.4f}")
