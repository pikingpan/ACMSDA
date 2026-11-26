# -*- coding: utf-8 -*-
"""核对 _tier3_table.json 与论文 Table 10 的 final D_XY 口径（末层 vs 全层均值）。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = json.load(open(os.path.join(ROOT, "results", "_tier3_table.json"),
                     encoding="utf-8"))
want = {"clean": 0.1261, "noise70": 0.2301, "imgn70": 0.2366}
print(f"{'tag':10s} {'d_xy_end(均值)':>14s} {'d_xy_last(末层)':>15s} {'论文表10':>10s}")
for r in rows:
    if r["tag"] in want:
        print(f"{r['tag']:10s} {r['d_xy_end']:14.4f} {r['d_xy_last']:15.4f} "
              f"{want[r['tag']]:10.4f}")
print("\n对照臂 R@1_end：")
for r in rows:
    if r["tag"] in want:
        print(f"  {r['tag']:10s} r1_i2t_end={r['r1_i2t_end']:.3f}")
