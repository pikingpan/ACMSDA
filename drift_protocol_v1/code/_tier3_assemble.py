# -*- coding: utf-8 -*-
"""T3 前置（与 IIMM 公式无关的部分）：把全部轨迹跑法汇成一张对照表。

输出 ``results/_tier3_table.json``，字段：
    tag, seed, noise, shuffle_image, full_finetune, nc_method,
    n_ckpt, step0, step_last,
    r1_i2t_0, r1_i2t_end, dR1, d_xy_0, d_xy_end, dDXY,
    d_xx_0, d_xx_end, d_yy_0, d_yy_end, self_end, rho

IIMM 的计算在 `code/_tier3_iimm.py` 里做，读这张表。
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
RESULT_DIR = os.path.join(ROOT, "results")


def spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def row_of(path):
    d = json.load(open(path, encoding="utf-8"))
    tr = d["trajectory"]
    c = d["config"]
    d0, d1 = tr[0], tr[-1]

    def prof(r):
        return np.asarray(r["d_xx"], float), np.asarray(r["d_yy"], float), \
               np.asarray(r["d_xy"], float)

    x0, y0, z0 = prof(d0)
    x1, y1, z1 = prof(d1)
    return {
        "tag": d["tag"],
        "seed": c.get("seed"),
        "noise": float(c.get("noise", 0.0)),
        "shuffle_image": bool(c.get("shuffle_image")),
        "full_finetune": bool(c.get("full_finetune")),
        "nc_method": c.get("nc_method") or "",
        "lora_r": c.get("lora_r"),
        "n_ckpt": len(tr),
        "step0": int(d0["step"]),
        "step_last": int(d1["step"]),
        "r1_i2t_0": float(d0["r1_i2t"]),
        "r1_i2t_end": float(d1["r1_i2t"]),
        "dR1": float(d1["r1_i2t"] - d0["r1_i2t"]),
        "d_xy_0": float(z0.mean()),
        "d_xy_end": float(z1.mean()),
        "dDXY": float(z1.mean() - z0.mean()),
        "d_xx_0": float(x0.mean()), "d_xx_end": float(x1.mean()),
        "d_yy_0": float(y0.mean()), "d_yy_end": float(y1.mean()),
        "d_xx_last": float(x1[-1]), "d_yy_last": float(y1[-1]),
        "d_xy_last": float(z1[-1]),
        "d_xx_last_0": float(x0[-1]), "d_yy_last_0": float(y0[-1]),
        "d_xy_last_0": float(z0[-1]),
        "self_end": float(d1["self_retrieval_last"]),
        "rho": spearman(x1, z1),
        "n_layers": len(z1),
    }


def main():
    files = sorted(glob.glob(os.path.join(RESULT_DIR, "trajectory_*.json")))
    files = [f for f in files if "summary" not in os.path.basename(f)]
    rows = []
    for f in files:
        try:
            rows.append(row_of(f))
        except Exception as e:
            print(f"[skip] {os.path.basename(f)}: {type(e).__name__}: {e}")
    rows.sort(key=lambda r: (r["noise"], r["shuffle_image"],
                             r["full_finetune"], r["nc_method"], r["seed"] or 0))
    out = os.path.join(RESULT_DIR, "_tier3_table.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"共 {len(rows)} 条轨迹 → {out}\n")
    hdr = (f"{'tag':22s} {'noise':>5s} {'img':>3s} {'ft':>3s} {'nc':>5s} "
           f"{'R@1_0':>6s} {'R@1_e':>6s} {'dR1':>7s} {'DXY_0':>7s} "
           f"{'DXY_e':>7s} {'dDXY':>7s} {'rho':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['tag']:22s} {r['noise']:5.2f} "
              f"{'Y' if r['shuffle_image'] else '.':>3s} "
              f"{'Y' if r['full_finetune'] else '.':>3s} "
              f"{(r['nc_method'] or '-'):>5s} "
              f"{r['r1_i2t_0']:6.3f} {r['r1_i2t_end']:6.3f} {r['dR1']:+7.3f} "
              f"{r['d_xy_0']:7.4f} {r['d_xy_end']:7.4f} {r['dDXY']:+7.4f} "
              f"{r['rho']:+7.3f}")


if __name__ == "__main__":
    main()
