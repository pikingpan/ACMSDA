"""
_g6_h0conv.py
=============
**P1 的两种 onset 口径**：`clean` 档的"命中"到底是**能力证据**还是**定义**？

背景（本脚本要回答的问题）
------------------------
`code/g6_report.py` 与 `code/g6_report_L.py` 在计算 `clean` 档的 onset 时
**不走匹配的 H0 参照**，而是用一个固定的数值地板：

    code/g6_report.py:27      ZERO_THR = 1e-6
    code/g6_report.py:104-108 def onset_for(d, runs, m):
                                  if d["condition"] == "clean":
                                      return first_over(prof(d, m), np.full(12, ZERO_THR))
    code/g6_report_L.py:42    ZERO_THR = 1e-6
    code/g6_report_L.py:146   on = onset(p, np.full(len(p), ZERO_THR))

而 `clean` 条件的定义就是"只对 $l\\ge l^*$ 挂 LoRA" ⇒ **$l<l^*$ 的层逐位不变**，
剖面在那里**精确为 0**。于是"第一个超过 $10^{-6}$ 的层" = "$l^*$"，
**对每一次运行都必然成立**。所以 `36/36` 是 `clean` 定义的**同义反复**，不是定位能力。

本脚本同时给出**匹配 H0 口径**（`uniform` 的 mean + 小样本预测区间乘子 × sd，
与 `code/g6_report.py:69` 的 `thr_from` 同式）下的读数，
并拆出**可测率**（剖面是否越过匹配阈值）——这才是非平凡的判据。

用法
----
    python -W ignore code\\_g6_h0conv.py
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import t as tdist

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
RES = os.path.join(ROOT, "results")

ZERO_THR = 1e-6          # 与两个报告脚本一致（`code/g6_report.py:27`）

# ⚠️ 2026-10-01 14:1x 修正（§8.5.1h）：本脚本原先硬写 `TAIL = 0.05` 且用 `ppf(1 - TAIL/2)`
# （**双侧**），而报告脚本的判据是 `code/g6_report.py:28` 的 `TAIL = 0.00135`（**单侧 3σ 名义**）。
# 两个偏差叠加（0.05→0.00135，且 /2→不除），使 §8.5.1d 的"匹配 H0"门槛**宽了约 1.75×**。
# 现在默认走**规范口径**（与 `thr_from` 同式），并可用 `H0_LEGACY=1` 复现旧读数以便对照。
LEGACY = os.environ.get("H0_LEGACY", "0") == "1"
TAIL = 0.05 if LEGACY else 0.00135
_DIV = 2.0 if LEGACY else 1.0


def _mult(n):
    """与 `code/g6_report.py:99` / `code/g6_report_L.py:105` 的 `thr_from` 同式。"""
    return float(tdist.ppf(1 - TAIL / _DIV, n - 1) * np.sqrt(1 + 1 / n))


def _load(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, pat))):
        try:
            with open(f, encoding="utf-8") as fh:
                out.append(json.load(fh))
        except Exception:                                               # noqa: BLE001
            continue
    return out


def prof(d, k):
    if k == "cka_vis":
        return np.asarray(d["cka_vis"], float)
    if k == "cka_txt":
        return np.asarray(d["cka_txt"], float)
    return np.asarray(d["metrics"][k]["profile"], float)


def first_over(p, thr):
    h = np.where(np.asarray(p, float) > np.asarray(thr, float))[0]
    return int(h[0]) if len(h) else None


def report(side, clean, uniform, keys):
    if not clean:
        print(f"### {side}：尚无 `clean` 结果")
        return
    have = []
    for k in keys:
        try:
            prof(clean[0], k)
            prof(uniform[0], k) if uniform else None
            have.append(k)
        except (KeyError, IndexError):
            continue
    if not uniform:
        print(f"### {side}：尚无 `uniform` 结果 ⇒ 只能确认 ZERO 口径（{len(clean)} 次 `clean`）")
        for k in have:
            hit = sum(1 for d in clean
                      if first_over(prof(d, k), ZERO_THR) == int(d["truth_range"][0]))
            print(f"- `{k}`：ZERO 口径 {hit}/{len(clean)}")
        return

    U = {k: np.stack([prof(d, k) for d in uniform]) for k in have}
    print(f"### {side}（`clean` {len(clean)} 次、`uniform` {len(uniform)} 次）")
    print()
    print(f"> 口径：`TAIL={TAIL}`、{'双侧（LEGACY）' if LEGACY else '**单侧**（与 `thr_from` 同式）'}；"
          f"乘子 $n={len(uniform)}$ ⇒ **{_mult(len(uniform)):.3f}**"
          f"（规范值 $n=12\\Rightarrow4.007$、$n=6\\Rightarrow5.948$）")
    print()
    print("| 剖面 | ZERO 口径（报告脚本现用） | 匹配 H0 口径（`uniform`） | 可测率 | 可测时命中 |")
    print("|---|---|---|---|---|")
    for k in have:
        mu, sd = U[k].mean(0), U[k].std(0, ddof=1)
        mult = _mult(len(U[k]))
        thr = mu + mult * sd
        z_hit = u_hit = u_det = 0
        byl = defaultdict(lambda: [0, 0])
        for d in clean:
            l0 = int(d["truth_range"][0])
            p = prof(d, k)
            z_hit += int(first_over(p, ZERO_THR) == l0)
            o = first_over(p, thr)
            u_det += int(o is not None)
            u_hit += int(o == l0)
            byl[l0][1] += 1
            byl[l0][0] += int(o is not None)
        bs = " ".join(f"{l}:{v[0]}/{v[1]}" for l, v in sorted(byl.items()))
        print(f"| `{k}` | **{z_hit}/{len(clean)}** | **{u_hit}/{len(clean)}** | "
              f"{u_det}/{len(clean)} | {u_hit}/{u_det} |")
        print(f"\n  - `{k}` 可测率 by $l^*$：{bs}\n")


def main():
    print("=== P1 的两种 onset 口径：`clean` 的命中是能力还是定义？===")
    print()
    print("> ZERO 口径 = `first_over(p, 1e-6)`（`code/g6_report.py:108`、`code/g6_report_L.py:146` 的 `clean` 分支）")
    print("> 匹配 H0 口径 = `uniform` 的 $\\mu+\\text{mult}\\cdot\\sigma$（`code/g6_report.py:69` `thr_from` 同式）")
    print(f"> **本跑的规范口径**：`TAIL = {TAIL}`、{'双侧（**LEGACY，非规范**）' if LEGACY else '单侧'}；"
          "改 `H0_LEGACY=1` 可复现 2026-10-01 14:0x 之前的旧读数（见 §8.5.1h）。")
    print()
    report("B/32", _load("g6_g6_clean*.json"), _load("g6_g6_uniform*.json"),
           ("cca", "cka", "cka_vis", "cka_txt"))
    print()
    L = _load("g6L_clean*.json")
    U = _load("g6L_uniform*.json")
    report("L/14", L, U, ("cca", "ckavis", "dxx"))
    print()
    print("> **为什么 ZERO 口径是定义**：`clean` 只对 $l\\ge l^*$ 挂 LoRA ⇒ $l<l^*$ 的层")
    print("> **逐位不变**、剖面在那里**精确为 0** ⇒ \"第一个超过 $10^{-6}$ 的层\"恒等于 $l^*$。")
    print("> ⇒ 它只能当**管线健全性对照**（注入确实从 $l^*$ 开始），")
    print("> **不得**作为定位能力证据，也**不得**据此算 $p$ 值（$H_0$ 为构造性零）。")
    print("> 非平凡的判据是**匹配 H0 口径**：可测率本身随 $l^*$ 迅速塌陷。")


if __name__ == "__main__":
    main()
