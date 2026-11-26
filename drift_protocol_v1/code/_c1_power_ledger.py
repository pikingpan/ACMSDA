# -*- coding: utf-8 -*-
"""
C1: 逐结论功效/MDE 账本  (审稿意见 M2 的应对)

================================================================================
预注册判据（本文件写定于运行之前；依据 notes/10 的 R1/R5 纪律）
================================================================================
对每个"存活主张"取它的跨种子配对差 {Delta_i}, i = 1..n：

    mean  = Delta_bar
    sd    = s                     (样本标准差, ddof = 1)
    MDE(n) = t_{0.975, n-1} * s / sqrt(n)      # 双侧 95% CI 半宽

判定（只有两种，无自由度）：

    ABOVE  <=>  |Delta_bar| >= MDE(n)      # CI 不含 0
    BELOW  <=>  |Delta_bar| <  MDE(n)

同时报告 ratio = |Delta_bar| / MDE(n)，p0 = 2^-n（全同号的零概率，
本文 :1172-1173 的口径），以及 n_needed（按同样 s 外推到 ratio=1 所需最小 n）。

不设第三条判据。ABOVE 的主张可继续按幅度引用；BELOW 的主张 ⇒ 触发 D4：
先加种子重跑，若仍 BELOW 则统一降级为"方向性证据"。

数据来源：P1--P7 的每个种子值逐字取自论文正文（PROV 列给行号）；
D 系列与 R 系列由 results/trajectory_summary.json 在本脚本内重算。
================================================================================
"""
from __future__ import print_function

import io
import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAJ = os.path.join(ROOT, "results", "trajectory_summary.json")

T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469,
        7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281, 11: 2.2010, 12: 2.1788,
        14: 2.1448, 19: 2.0930, 23: 2.0687, 27: 2.0518, 29: 2.0452}


def t975(df):
    if df in T975:
        return T975[df]
    return 1.96 + 2.4 / max(df, 1)


def stats(vals):
    n = len(vals)
    mean = sum(vals) / float(n)
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / float(n - 1)) if n > 1 else float("nan")
    m = t975(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return mean, sd, m, n


def verdict(mean, m):
    if m != m or m == 0:
        return "n/a"
    return "ABOVE" if abs(mean) >= m else "**BELOW**"


def ratio(mean, m):
    return float("nan") if (m != m or m == 0) else abs(mean) / m


def n_needed(mean, sd, cap=400):
    if sd != sd or sd == 0:
        return 1
    for n in range(2, cap + 1):
        if abs(mean) >= t975(n - 1) * sd / math.sqrt(n):
            return n
    return None


def spearman(a, b):
    def rank(x):
        idx = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and x[idx[j + 1]] == x[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = math.sqrt(sum((ra[i] - ma) ** 2 for i in range(n)))
    db = math.sqrt(sum((rb[i] - mb) ** 2 for i in range(n)))
    return float("nan") if (da == 0 or db == 0) else num / (da * db)


# 逐种子值逐字取自论文正文；PROV 为行号
LEDGER = [
    ("P1", "full FT: cross-modal drift rises (Form A)", ":1398",
     "d_xy", [0.045, 0.043, 0.040], "3/3 pos"),
    ("P2", "full FT: i2t R@1 falls (Form A)", ":1399",
     "r1_i2t", [-0.144, -0.097, -0.092], "3/3 neg"),
    ("P3", "BiCro lowers drift vs matched control", ":1594",
     "d_xy", [-0.04327, -0.04171, -0.02913], "3/3 neg"),
    ("P4", "BiCro improves retrieval vs control", ":1592",
     "r1_i2t", [0.0660, 0.0270, 0.0070], "3/3 pos"),
    ("P5", "BiCro lowers text-side drift", ":1596",
     "d_yy", [-0.03380, -0.01467, -0.01537], "3/3 neg"),
    ("P6", "BiCro vision-side drift (descriptive)", "sec:exp-nc",
     "d_xx", [-0.00739, -0.01005, -0.00803], "3/3 neg"),
    ("P7", "peak x9: paired response at l*=4 start layer", ":1815",
     "diff", [0.0737, 0.0641, 0.0795], "3/3 pos, margin 1.13x"),
]


def rows():
    """按去掉 _s<seed> 后缀的基名分组（同一条轨迹每种子一个文件）。"""
    recs = json.load(io.open(TRAJ, encoding="utf-8"))
    grp = {}
    for r in recs:
        if r.get("shuffle_image"):
            continue
        base = re.sub(r"_s\d+$", "", r["tag"])
        grp.setdefault(base, []).append(r)
    return grp


def main():
    print("=" * 96)
    print("C1: per-claim power / MDE ledger")
    print("criterion (pre-registered): |mean| >= MDE(n) = t_{.975,n-1} * sd / sqrt(n)")
    print("=" * 96)

    grp = rows()

    # ---- [1] recomputation cross-check -----------------------------------
    print("\n[1] recomputed from results/trajectory_summary.json (cross-check vs paper)")
    print("    %-14s %3s %9s %9s %9s %9s   %s" %
          ("tag", "n", "end_dxy", "end_dxx", "end_dyy", "r1_i2t", "rho(dxx,dxy) per traj"))
    for tag in ("clean", "noise30", "noise50", "noise70", "noise90", "imgn70",
                "fullft_c", "fullft_n70"):
        rs = grp.get(tag)
        if not rs:
            continue
        rho = [spearman(r["dxx_end_per_layer"], r["dxy_end_per_layer"]) for r in rs]
        rho = [x for x in rho if x == x]
        print("    %-14s %3d %9.4f %9.4f %9.4f %9.4f   %+.3f  (n=%d, %d neg)" %
              (tag, len(rs),
               sum(r["end_dxy"] for r in rs) / len(rs),
               sum(r["end_dxx"] for r in rs) / len(rs),
               sum(r["end_dyy"] for r in rs) / len(rs),
               sum(r["r1_i2t_end"] for r in rs) / len(rs),
               sum(rho) / len(rho) if rho else float("nan"),
               len(rho), sum(1 for x in rho if x < 0)))

    # ---- [2] ledger ------------------------------------------------------
    print("\n[2] ledger")
    print("    %-4s %-44s %-11s %2s %10s %9s %8s %7s %6s  %-9s %s" %
          ("id", "claim", "quantity", "n", "mean", "sd", "MDE", "ratio",
           "p0", "verdict", "note"))
    below = []
    for cid, claim, prov, qty, vals, note in LEDGER:
        mean, sd, m, n = stats(vals)
        v = verdict(mean, m)
        if v.startswith("**"):
            below.append((cid, claim, prov, qty, mean, sd, m, ratio(mean, m), n, note))
        print("    %-4s %-44s %-11s %2d %10.4f %9.4f %8.4f %7.2f %6s  %-9s %s" %
              (cid, claim[:44], qty, n, mean, sd, m, ratio(mean, m),
               "2^-%d" % n, v, note))

    # ---- [3] claims computed straight from the trajectory records --------
    print("\n[3] claims computed from trajectory records")
    print("    %-4s %-44s %-11s %2s %10s %9s %8s %7s %6s  %s" %
          ("id", "claim", "quantity", "n", "mean", "sd", "MDE", "ratio",
           "p0", "verdict"))
    computed = []
    for tag in ("clean", "noise70"):
        rs = grp.get(tag, [])
        if len(rs) < 2:
            continue
        d = [r["drift_com_dxx"] - r["drift_com"] for r in rs]
        computed.append(("D-%s" % tag, "depth centroid gap D_XX - D_XY (%s)" % tag,
                         ":1363-1366", "layers", d))
    for tag in ("clean", "noise70"):
        rs = grp.get(tag, [])
        if len(rs) < 2:
            continue
        rho = [spearman(r["dxx_end_per_layer"], r["dxy_end_per_layer"]) for r in rs]
        computed.append(("R-%s" % tag, "rho(D_XX,D_XY) across layers (%s)" % tag,
                         ":1367-1368", "rho", rho))
    for cid, claim, prov, qty, vals in computed:
        mean, sd, m, n = stats(vals)
        v = verdict(mean, m)
        if v.startswith("**"):
            below.append((cid, claim, prov, qty, mean, sd, m, ratio(mean, m), n, ""))
        print("    %-4s %-44s %-11s %2d %10.4f %9.4f %8.4f %7.2f %6s  %s" %
              (cid, claim[:44], qty, n, mean, sd, m, ratio(mean, m),
               "2^-%d" % n, v))

    # ---- [4] verdict -----------------------------------------------------
    print("\n[4] verdict")
    if not below:
        print("    no surviving claim falls below its MDE  =>  D4 not triggered")
    else:
        print("    %d surviving claim(s) below MDE  =>  D4 triggered (add seeds):"
              % len(below))
        for cid, claim, prov, qty, mean, sd, m, rr, n, note in below:
            need = n_needed(mean, sd)
            print("      %-8s %-46s (%s)" % (cid, claim[:46], prov))
            print("               mean=%+.4f  sd=%.4f  MDE(n=%d)=%.4f  ratio=%.2f"
                  % (mean, sd, n, m, rr))
            print("               with the same sd, needs n >= %s  %s"
                  % (need if need else ">400", note))
    print("")


if __name__ == "__main__":
    main()
