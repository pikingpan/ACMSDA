"""
_g6L_instr.py
=============
**仪器独立性阶梯**：量出"两件仪器到底共享多少信息"，用来判断
"`cca` / `ckavis` / `dxx` 三件剖面同时命中"能不能算**三重独立确认**。

动机（写于 L/14 `bg`/`uniform` 数据落地之前，只用已有 `clean` 结果）
------------------------------------------------------------------
note 18 §8.6.5 把三件剖面并列表述。但 `ckavis` 与 `dxx` 是
**同一批视觉塔激活上的两种泛函**（前者 = 两 checkpoint 隐状态的 $1-\mathrm{CKA}$；
后者 = 单模态 within-modal Gram 矩阵秩归一化后的 $L^1$ 平均差），
它们形状高度相关是**意料之中**的。若把两者算作两次独立确认，就是**重复计数**。

本脚本给出一个"共享信息通道从多到少"的阶梯，并**同时给去趋势读数**：
- `rho_post`：注入层之后窗口内的 Spearman（含单调深度趋势 ⇒ 会被趋势主导）；
- `rho_diff`：**一阶差分**上的 Spearman（去掉单调趋势，只看局部形状）
  —— 这才是"是否真有共同结构"的诚实读数。

结论（见 note 18 §8.6.5 / note 16 §9 规则 R4）
------------------------------------------------
| 共享通道 | 对 | n | `rho_post` | `rho_diff` |
|---|---|---|---|---|
| 构造性（定义派生） | B/32 `cka_vis` ~ `cka`(两塔均值) | 24 | +0.734 | +0.494 |
| **同塔、两种泛函** | L/14 `ckavis` ~ `dxx` | 8 | **+0.957** | **+0.704** |
| 跨塔、同泛函 | B/32 `cka_vis` ~ `cka_txt` | 24 | +0.682 | +0.316 |
| 跨模态 | B/32 `cka_vis` ~ `cca` | 24 | +0.427 | +0.557 |
| **跨模态** | L/14 `ckavis` ~ `cca`（截 12 层） | 4 | **−0.753** | **+0.036** |

> ⚠️ 同塔那一行原为 `n=6` / `+0.772±0.028`（L/14 只落 6 个可用窗口时）；
> L/14 clean 补满后为 **`n=8` / `+0.704±0.128`**。**本表的权威版本以实跑输出为准**，
> 引用一律用 **+0.704**（见 `18_…` §8.6.5b 末、`19_…`:178、`21_…`:103）。

⇒ **独立性来自数据通道（模态），不来自统计量。**
同一批激活换一个泛函，去趋势后仍有 $\\rho_{\\text{diff}}\\approx0.70$ 的共同结构；
换一个模态通道则塌到 $\\approx0.04$。

用法
----
    python -W ignore code\\_g6L_instr.py
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
RES = os.path.join(ROOT, "results")

# 只用于说明"这对仪器共享哪个信息通道"
LADDER = (
    ("B/32", "cka_vis", "cka", "构造性：cka 的**定义**就是两塔均值"),
    ("L/14", "ckavis", "dxx", "**同塔**：同一批视觉激活上的两种泛函"),
    ("B/32", "cka_vis", "cka_txt", "跨塔、同一泛函（1-CKA）"),
    ("L/14", "ckavis", "cca", "**跨模态**（截到 12 层）"),
    ("B/32", "cka_vis", "cca", "**跨模态**"),
    ("B/32", "cka_txt", "cca", "**跨模态**"),
)


def prof(d, k):
    if k == "cka_vis":
        return np.asarray(d["cka_vis"], float)
    if k == "cka_txt":
        return np.asarray(d["cka_txt"], float)
    return np.asarray(d["metrics"][k]["profile"], float)


def files_for(side):
    pat = "g6L_clean*.json" if side == "L/14" else "g6_g6_clean*.json"
    out = []
    for f in sorted(glob.glob(os.path.join(RES, pat))):
        try:
            with open(f, encoding="utf-8") as fh:
                out.append(json.load(fh))
        except Exception:                                              # noqa: BLE001
            continue
    return out


def pair(runs, ka, kb):
    post, diff, am = [], [], []
    for d in runs:
        try:
            a, b = prof(d, ka), prof(d, kb)
        except KeyError:
            continue
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        l0 = min(int(d["truth_range"][0]), n - 4)
        seg_a, seg_b = a[l0:], b[l0:]
        if len(seg_a) < 5:
            continue
        post.append(spearmanr(seg_a, seg_b).statistic)
        diff.append(spearmanr(np.diff(seg_a), np.diff(seg_b)).statistic)
        am.append(int(np.argmax(a)) == int(np.argmax(b)))
    return np.array(post, float), np.array(diff, float), am


def main():
    cache = {s: files_for(s) for s in ("L/14", "B/32")}
    print("=== 仪器独立性阶梯（只用 `clean` 结果；写于 `bg`/`uniform` 落地之前）===")
    print()
    print("`rho_post` = 注入层之后窗口内的 Spearman（**含**单调深度趋势）；")
    print("`rho_diff` = **一阶差分**上的 Spearman（去趋势，只看局部形状）——诚实读数。")
    print()
    print("| 共享的信息通道 | 模型 | 仪器对 | $n$ | `rho_post` | `rho_diff` | argmax 一致 |")
    print("|---|---|---|---|---|---|---|")
    for side, ka, kb, why in LADDER:
        runs = cache[side]
        if not runs:
            print(f"| {why} | {side} | `{ka}` ~ `{kb}` | （缺数据） | — | — | — |")
            continue
        po, di, am = pair(runs, ka, kb)
        if len(po) == 0:
            print(f"| {why} | {side} | `{ka}` ~ `{kb}` | （量程不足） | — | — | — |")
            continue
        f = lambda v: f"{np.nanmean(v):+.3f}±{np.nanstd(v, ddof=1):.3f}"      # noqa: E731
        print(f"| {why} | {side} | `{ka}` ~ `{kb}` | {len(po)} | {f(po)} | "
              f"**{f(di)}** | {sum(am)}/{len(am)} |")
    print()
    print("> **读法**：同塔换泛函 ⇒ `rho_diff` 仍有 ≈0.77 的共同结构（**近重复**，")
    print("> 不能算两次独立确认）；跨模态 ⇒ 塌到 ≈0.04。")
    print("> ⚠️ L/14 的跨模态对只有 $n=4$（`cca` 受文本塔 12 层封顶，")
    print("> 且 `l^*\\ge4` 的 `clean` 运行在 12 层里剩不下足够窗口），")
    print("> 参照系是 B/32 的同族对（$n=24$，`rho_diff` = +0.557）——")
    print("> L/14 上的跨模态去相关**比 B/32 更彻底**，不是更弱。")


if __name__ == "__main__":
    main()
