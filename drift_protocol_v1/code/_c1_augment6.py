# -*- coding: utf-8 -*-
"""
C1 账本的 n=6 扩展读数（D4 的执行，配合 notes/29_T2功效扩展预注册.md）。

================================================================================
预注册（本文件写定于扩展运行完成之前；判定口径逐字取自 notes/29 §5）
================================================================================
每条主张取它的**跨种子配对差** {Delta_i}, i = 1..n（同一 seed 下 bicro - vanilla）：

    MDE(n) = t_{0.975,n-1} * sd / sqrt(n)
    ABOVE  <=>  |mean| >= MDE(n)
    BELOW  <=>  |mean| <  MDE(n)

正式决策**只对 P4 与 P5 作出**（notes/29 §5 写定的三条路径，无自由度）：

    PASS-UPGRADE  ：P4 与 P5 **都** ABOVE  =>  §4.5 与 Limitations (xii)
                    的「3/3」改写为「6/6」，并补报新 mean±sd 与 MDE 余量
    PARTIAL       ：恰好一条 ABOVE，另一条按原样降级
    DOWNGRADE     ：**都**仍 BELOW  =>  按用户 D4 裁定统一降级为
                    「方向性证据（sign statement）」：正文写 n/6 同号、
                    零概率 2^-n、未达 MDE

**不做序贯检验**：本次之后不再加种子够显著性（notes/29 §5 明文）。

内置交叉核验：扩展前的 3 个种子必须**逐位复现**论文正文记录的 P3/P4/P5/P6
数值（`paper_n3`），否则本脚本拒绝给出 n=6 判定 —— 防止配对口径悄悄漂移。
================================================================================
"""
from __future__ import annotations

import io
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")
OUT = os.path.join(RESULT_DIR, "_c1_augment6.txt")

T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764,
        5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060}

SEEDS = (20260926, 20260927, 20260928, 20260929, 20260930, 20260931)
ARMS = {"vanilla": "noise70", "bicro": "nc_bicro"}

# 论文正文记录的 n=3 配对差（逐字取自 §4.5 与正文；用于交叉核验）
# (id, 说明, json 字段路径, paper_n3, atol)
CLAIMS = [
    ("P3", "BiCro 降低漂移（末检查点 d_xy 全层均值配对差）", "d_xy_end",
     [-0.04327, -0.04171, -0.02913], 5e-6),
    ("P4", "BiCro 改善检索（末检查点 i2t R@1 配对差）", "r1_i2t_end",
     [0.0660, 0.0270, 0.0070], 5e-5),
    ("P5", "BiCro 降低文本侧漂移（末检查点 d_yy 配对差）", "d_yy_end",
     [-0.03380, -0.01467, -0.01537], 5e-6),
    ("P6", "BiCro 视觉侧漂移（描述性；末检查点 d_xx 配对差）", "d_xx_end",
     [-0.00739, -0.01005, -0.00803], 5e-6),
]

LINES: list[str] = []


def say(s: str = "") -> None:
    LINES.append(s)
    print(s)


def suffix(seed: int) -> str:
    return "" if seed == 20260926 else "_s%d" % seed


def load_metrics(tag: str):
    p = os.path.join(RESULT_DIR, "trajectory_%s.json" % tag)
    if not os.path.isfile(p):
        return None
    with io.open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    c = d.get("config") or {}
    tr = d.get("trajectory") or []
    if not tr:
        return None
    last = tr[-1]
    return {
        "d_xy_end": float(np.asarray(last["d_xy"], float).mean()),
        "d_yy_end": float(np.asarray(last["d_yy"], float).mean()),
        "d_xx_end": float(np.asarray(last["d_xx"], float).mean()),
        "r1_i2t_end": float(last["r1_i2t"]),
        "seed": c.get("seed"),
        "nc_method": c.get("nc_method") or "",
        "noise": c.get("noise"),
        "shuffle_image": bool(c.get("shuffle_image")),
        "full_finetune": bool(c.get("full_finetune")),
    }


def stats(vals):
    n = len(vals)
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else float("nan")
    m = T975[n - 1] * sd / math.sqrt(n) if n > 1 else float("nan")
    return mean, sd, m, n


def verdict(mean, m):
    if m != m or m == 0:
        return "n/a"
    return "ABOVE" if abs(mean) >= m else "BELOW"


def main() -> int:
    say("=" * 92)
    say("C1 账本 n=6 扩展读数　（预注册：notes/29_T2功效扩展预注册.md §5）")
    say("=" * 92)

    # ---------- 装载 ----------
    say("")
    say("[0] 装载 bicro / vanilla 两侧")
    M = {a: {} for a in ARMS}
    for arm, pre in ARMS.items():
        for s in SEEDS:
            tag = pre + suffix(s)
            m = load_metrics(tag)
            if m is None:
                say("    MISSING  %-26s" % tag)
                continue
            bad = []
            want = "" if arm == "vanilla" else arm
            if m["nc_method"] != want:
                bad.append("nc_method=%r(期望 %r)" % (m["nc_method"], want))
            if m["shuffle_image"]:
                bad.append("shuffle_image=True")
            if m["full_finetune"]:
                bad.append("full_finetune=True")
            flag = ("  !! " + "; ".join(bad)) if bad else ""
            say("    ok  %-26s seed=%s  r1_i2t=%.4f  d_xy=%.5f  d_yy=%.5f  d_xx=%.5f%s"
                % (tag, m["seed"], m["r1_i2t_end"], m["d_xy_end"], m["d_yy_end"],
                   m["d_xx_end"], flag))
            M[arm][s] = m

    usable = [s for s in SEEDS if s in M["bicro"] and s in M["vanilla"]]
    say("")
    say("    两侧都齐的种子 = %s   （n = %d）" % (usable, len(usable)))
    if len(usable) < 3:
        say("    ⚠ 少于 3 个种子，无法做任何判定。")
        return 2

    # ---------- 交叉核验：前 3 个种子必须复现论文 ----------
    say("")
    say("[1] 交叉核验：扩展前 3 个种子必须逐位复现论文记录的 n=3 数值")
    base = [s for s in (20260926, 20260927, 20260928) if s in usable]
    ok_xcheck = True
    diffs_all = {}
    for cid, desc, key, pv, atol in CLAIMS:
        d3 = [M["bicro"][s][key] - M["vanilla"][s][key] for s in base]
        diffs_all[cid] = [(s, M["bicro"][s][key] - M["vanilla"][s][key]) for s in usable]
        if len(base) == 3:
            worst = max(abs(a - b) for a, b in zip(d3, pv))
            good = worst <= atol
            ok_xcheck = ok_xcheck and good
            say("    %-3s 复现 %s   最大偏差 %.2e (atol %.0e)   %s"
                % (cid, " ".join("%+.5f" % v for v in d3), worst, atol,
                   "✅" if good else "❌ 与论文不符"))
        else:
            say("    %-3s 跳过（基础种子只有 %d 个）" % (cid, len(base)))
    if not ok_xcheck:
        say("")
        say("    ❌ 交叉核验失败 ⇒ 配对口径已漂移，**拒绝给出 n=6 判定**。")
        return 3

    # ---------- n=3 vs n=6 对照 ----------
    say("")
    say("[2] 逐主张：n=3 与扩展后对照")
    say("    %-3s %-46s %3s %10s %9s %8s %7s  %s"
        % ("id", "主张", "n", "mean", "sd", "MDE", "ratio", "verdict"))
    res = {}
    for cid, desc, key, pv, atol in CLAIMS:
        say("    " + "-" * 88)
        for lab, ss in (("n=3", base), ("扩展", usable)):
            vals = [M["bicro"][s][key] - M["vanilla"][s][key] for s in ss]
            mean, sd, m, n = stats(vals)
            v = verdict(mean, m)
            rr = abs(mean) / m if m == m and m > 0 else float("nan")
            say("    %-3s %-46s %3d %10.5f %9.5f %8.5f %7.2f  %s"
                % (cid if lab == "n=3" else "", desc[:46] if lab == "n=3" else "", n,
                   mean, sd, m, rr, v))
            if lab == "扩展":
                signs = sum(1 for x in vals if x > 0), sum(1 for x in vals if x < 0)
                res[cid] = (mean, sd, m, n, v, rr, signs)
    say("")
    say("    逐种子配对差（bicro - vanilla）：")
    for cid, desc, key, pv, atol in CLAIMS:
        say("      %-3s %s" % (cid, "  ".join("%d:%+.5f" % (s, v)
                                              for s, v in diffs_all[cid])))

    # ---------- 决策（只对 P4 / P5） ----------
    say("")
    say("=" * 92)
    say("[3] 决策（notes/29 §5 三条路径，只对 P4 与 P5）")
    v4 = res["P4"][4]
    v5 = res["P5"][4]
    say("    P4 = %-6s (ratio %.2f, n=%d)" % (v4, res["P4"][5], res["P4"][3]))
    say("    P5 = %-6s (ratio %.2f, n=%d)" % (v5, res["P5"][5], res["P5"][3]))
    say("")
    if v4 == "ABOVE" and v5 == "ABOVE":
        path = "PASS-UPGRADE"
        say("    >> %s：§4.5 与 Limitations (xii) 的「3/3」改写为「%d/%d」，"
            % (path, res["P4"][3], res["P4"][3]))
        say("       并补报新 mean±sd 与 MDE 余量。")
    elif v4 == "ABOVE" or v5 == "ABOVE":
        path = "PARTIAL"
        up = "P4" if v4 == "ABOVE" else "P5"
        dn = "P5" if v4 == "ABOVE" else "P4"
        say("    >> %s：%s 升级为幅度主张；%s 仍低于 MDE ⇒ 降级为方向性证据。" % (path, up, dn))
    else:
        path = "DOWNGRADE"
        say("    >> %s：两条都仍低于 MDE ⇒ 按用户 D4 裁定统一降级为「方向性证据」。"
            % path)
        for cid in ("P4", "P5"):
            mean, sd, m, n, v, rr, (pos, neg) = res[cid]
            say("       %s：n=%d，%d/%d 同号，零概率 2^-%d = %.4f，"
                "mean=%+.5f 未达 MDE=%.5f（ratio %.2f）"
                % (cid, n, max(pos, neg), n, n, 2.0 ** -n, mean, m, rr))
    say("    注意：**不做序贯检验**，本次之后不再加种子够显著性（notes/29 §5）。")
    say("=" * 92)

    with io.open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print("\n写入 %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
