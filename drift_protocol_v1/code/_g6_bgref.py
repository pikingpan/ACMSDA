"""用**条件字段**（不是文件名）选参照，复核 B/32 分布式档的 P3。

教训：先前用 `results/g6_g6_uniform*.json` 抓参照，漏掉了
`g6_g6_unibm3_*.json` / `g6_g6_unibm10_*.json`（condition 分别是
`uniform_bm3` / `uniform_bm10`）——差点把**正确**的设计误判为错误。
⇒ 选运行一律用 `d["condition"]`，不用文件名 glob。

本脚本给出规则 R1 的**第三个实例**：同一个 `bg10` 档，
用 ×1 的 `uniform` 当参照 vs 用预算匹配的 `uniform_bm10` 当参照，
"落在区间"的结论方向是否改变。
"""
import collections
import glob
import json
import os

import numpy as np
from scipy.stats import t as tdist

# ⚠️ 2026-10-01 14:1x 修正（§8.5.1h）：本脚本原先硬写 `TAIL = 0.025`，
# 而报告脚本的判据是 `code/g6_report.py:28` 的 `TAIL = 0.00135`（单侧 3σ 名义）。
# 两者对 n=12 参照的乘子是 2.291 vs 4.007（**宽 1.75×**），对 n=3 参照是 4.968 vs 22.177（**宽 4.46×**）
# ⇒ §8.5.2d 的表此前是在**偏宽**的阈值下算的。现默认规范口径，`H0_LEGACY=1` 复现旧读数。
LEGACY = os.environ.get("H0_LEGACY", "0") == "1"
TAIL = 0.025 if LEGACY else 0.00135


def prof(d, k):
    v = d["metrics"][k]
    return np.array(v["profile"] if isinstance(v, dict) else v, float)


def onset(p, thr):
    h = np.where(np.asarray(p, float) > np.asarray(thr, float))[0]
    return int(h[0]) if len(h) else None


RUNS = []
for p in sorted(glob.glob("results/g6_g6_*.json")):
    RUNS.append(json.load(open(p, encoding="utf-8")))
BY = collections.defaultdict(list)
for d in RUNS:
    BY[d["condition"]].append(d)

print("条件清单：", {k: len(v) for k, v in sorted(BY.items())})
for c in ("uniform_bm3", "uniform_bm10", "uniform", "uniform10"):
    if BY[c]:
        d = BY[c][0]
        b = d.get("boost")
        tot = sum(float(v) for v in b.values()) if b else (12.0 if not b else None)
        print(f"  {c:<14} n={len(BY[c])}  boost={'全 1.0（无）' if not b else b}  总预算={tot}")


def thr_of(ref, k):
    rs = np.array([prof(d, k) for d in BY[ref]])
    if len(rs) < 2:
        return None, float("nan"), len(rs)
    mu, sd = rs.mean(0), rs.std(0, ddof=1)
    mult = float(tdist.ppf(1 - TAIL, len(rs) - 1) * np.sqrt(1 + 1 / len(rs)))
    return mu + mult * sd, mult, len(rs)


print()
print(f"> 口径：`TAIL = {TAIL}`（{'**LEGACY，偏宽，仅供对照**' if LEGACY else '规范，单侧'}）；"
      "改 `H0_LEGACY=1` 复现 §8.5.2d 首次记录的旧读数。")
print()
for cond, refs in (("bg", ("uniform", "uniform_bm3")),
                   ("bg10", ("uniform", "uniform10", "uniform_bm10"))):
    for k in ("cca", "cka"):
        print(f"===== {cond} / {k} " + "=" * 40)
        for ref in refs:
            if not BY[ref]:
                print(f"  参照 {ref}: 缺")
                continue
            thr, mult, n = thr_of(ref, k)
            if thr is None:
                print(f"  参照 {ref}: n={n} <2 ⇒ 无阈值")
                continue
            rows = []
            for d in sorted(BY[cond], key=lambda x: (x["truth_range"][0], x.get("seed"))):
                lo, hi = d["truth_range"]
                o = onset(prof(d, k), thr)
                rows.append((lo, hi, o))
            inr = sum(1 for lo, hi, o in rows if o is not None and lo <= o <= hi)
            ex = sum(1 for lo, hi, o in rows if o == lo)
            none = sum(1 for _, _, o in rows if o is None)
            print(f"  参照 {ref:<14} n={n} 乘子 {mult:.3f}  onset={[o for *_ , o in rows]}")
            print(f"      落在区间 {inr}/{len(rows)}　精确=起点 {ex}/{len(rows)}　不可测 {none}/{len(rows)}")
