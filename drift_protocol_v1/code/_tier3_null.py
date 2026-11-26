# -*- coding: utf-8 -*-
"""T3 基础设施（与 IIMM 公式无关的部分）：
在本度量下计算 Spearman(ΔD_XY, ΔR@1)，并给出预注册 §4.4 要求的置换零分布。

输出 results/_tier3_null.txt
置换次数 1e5，种子 20261002（notes/28 §4.4 写定）。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_PERM = 100_000
SEED = 20261002


def _avg_rank(x):
    """平均秩（并列取平均）——argsort(argsort()) 对并列值会按出现顺序破并列，
    在 dR@1 这类有大量重复取值的量上会给出偏差（实测 -0.8331 vs 正确 -0.8295）。"""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def spearman(a, b):
    ra = _avg_rank(a); rb = _avg_rank(b)
    ra = ra - ra.mean(); rb = rb - rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


rows = json.load(open(os.path.join(ROOT, "results", "_tier3_table.json"),
                     encoding="utf-8"))
print(f"轨迹数 = {len(rows)}（要求 28）")
assert len(rows) == 28, "轨迹数不是 28"

dxy = [r["dDXY"] for r in rows]
dr1 = [r["dR1"] for r in rows]

rho = spearman(dxy, dr1)
rng = np.random.default_rng(SEED)
null = np.empty(N_PERM)
dr1a = np.asarray(dr1, float)
for i in range(N_PERM):
    null[i] = spearman(dxy, rng.permutation(dr1a))
lo, hi = np.percentile(null, [2.5, 97.5])
p2 = 2.0 * min((null <= rho).mean(), (null >= rho).mean())

lines = []
lines.append("T3 基线（本度量）——结果 _tier3_null.txt")
lines.append(f"轨迹数 = {len(rows)}")
lines.append(f"Spearman(ΔD_XY, ΔR@1) over 28 runs = {rho:+.4f}")
lines.append(f"置换零分布 n={N_PERM} seed={SEED}: "
             f"mean={null.mean():+.4f} sd={null.std():.4f} "
             f"95%=[{lo:+.4f}, {hi:+.4f}]")
lines.append(f"双边置换 p = {p2:.4g}")
lines.append("")
lines.append(f"ΔD_XY: min={min(dxy):+.4f} max={max(dxy):+.4f} "
             f"正号 {sum(1 for v in dxy if v > 0)}/28")
lines.append(f"ΔR@1 : min={min(dr1):+.4f} max={max(dr1):+.4f} "
             f"正号 {sum(1 for v in dr1 if v > 0)}/28")
lines.append("")
lines.append("— 8 组均值上的 Spearman(ΔD_XY, ΔR@1) —")
groups = {}
for r in rows:
    n = round(float(r["noise"]), 2)
    if r["full_finetune"]:
        key = ("fullft", n)
    elif r["shuffle_image"]:
        key = ("imgn", n)
    else:
        key = ("text", n)
    groups.setdefault(key, []).append(r)
ok = sorted(groups)
gm_dxy = [float(np.mean([x["dDXY"] for x in groups[k]])) for k in ok]
gm_dr1 = [float(np.mean([x["dR1"] for x in groups[k]])) for k in ok]
lines.append(f"  groups={ok}")
lines.append(f"  mean ΔD_XY={[round(v, 4) for v in gm_dxy]}")
lines.append(f"  mean ΔR@1 ={[round(v, 4) for v in gm_dr1]}")
lines.append(f"  Spearman = {spearman(gm_dxy, gm_dr1):+.4f}")

txt = "\n".join(lines)
out = os.path.join(ROOT, "results", "_tier3_null.txt")
open(out, "w", encoding="utf-8").write(txt + "\n")
print(txt)
print(f"\n→ {out}")
