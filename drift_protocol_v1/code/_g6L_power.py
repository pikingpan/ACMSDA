# -*- coding: utf-8 -*-
"""
_g6L_power.py — **功效预注册**（写于 L/14 的 bg / uniform 数据落地之前）

动机
----
note 18 §8.6.3b 给 `bg` 档预注册了三条可证伪预测，判定形式是
「逐种子 Δ 的符号 + n/2」。但 L/14 每个区间**只有 2 个种子**
（`_sweep_L14.py` 的 `TRAIN_SEEDS = (20261002, 20261011)`），
而 B/32 同位置有 3 个种子。n 从 3 降到 2 时：

  * **匹配 H0 的阈值乘数**从 22.18 暴涨到 ~291（df 从 2 降到 1，t 分布的重尾）；
  * **符号一致的概率**从 1/8 升到 1/4。

本脚本把这两件事算成数字，好在数据到达**之前**就知道
"哪些读数是可判读的、哪些只是描述"——避免 17:00 收尾时把 2/2 写成证据。

用法
----
    python -W ignore code\_g6L_power.py
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
from scipy import stats as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TAIL = 0.00135          # 与 code/g6_report.py:28 / code/g6_report_L.py:43 同值
ALPHA = 1.0 - TAIL


def mult(n):
    """code/g6_report.py:99 / code/g6_report_L.py:105 的乘子公式（单侧）。"""
    return float(st.t.ppf(ALPHA, n - 1) * np.sqrt(1.0 + 1.0 / n))


def main():
    print("=" * 96)
    print("功效预注册：L/14 的 bg 判定形式（n=2）到底能测到什么")
    print(f"（写于 bg/uniform 落地之前；TAIL={TAIL}，单侧，与两报告脚本同式）")
    print("=" * 96)
    print()

    # ---------- ① 阈值乘数随 n 的暴涨 ----------
    print("### ① 匹配 H0 的阈值乘数 $t_{1-\\alpha}(n-1)\\sqrt{1+1/n}$")
    print()
    print("| $n$ | df | $t_{1-\\alpha}$ | 乘数 | 相对 $n=2$ |")
    print("|---|---|---|---|---|")
    m2 = mult(2)
    for n in (2, 3, 6, 12):
        t = float(st.t.ppf(ALPHA, n - 1))
        print(f"| {n} | {n-1} | {t:.3f} | **{mult(n):.3f}** | {mult(n)/m2:.4f}× |")
    print()
    print(f"⇒ L/14 的配对设计每区间 **$n=2$** ⇒ 乘子 **{m2:.1f}**。")
    print(f"   作为对照：B/32 的 `bg` 是 $n=3$ ⇒ {mult(3):.3f}；`uniform` 是 $n=12$ ⇒ {mult(12):.3f}。")
    print()
    print("> **含义**：任何「配对 + 阈值」的检验在 $n=2$ 上都不可能通过——"
          f"阈值高达 $\\Delta > {m2:.0f}\\times sd_\\Delta$。")
    print("> 因此 §8.6.3b 的判定**只能**是「逐种子符号 + $n/2$」的形式，")
    print("> 而它必须被明确标为**描述性**而非证据。")
    print()

    # ---------- ② 符号一致的零假设概率 ----------
    print("### ② 「逐种子符号一致」在 H0 下的概率")
    print()
    print("H0：每个种子的 $\\Delta$ 关于 0 对称 ⇒ 命中预测符号的概率 $=1/2$。")
    print()
    print("| 设计 | 每区间种子数 $n$ | 单条预测 $P(n/n)$ | 两条独立预测同时成立 | $p$ |")
    print("|---|---|---|---|---|")
    for label, n in (("B/32 的 `bg`/`bg10`", 3), ("**L/14 的 `bg`**", 2)):
        p1 = 0.5 ** n
        p2 = p1 ** 2
        print(f"| {label} | {n} | {p1:.4f} | {p2:.6f} | **{p2:.3f}** |")
    print()
    print("⇒ L/14 的两条区间预测**同时**按预测方向成立，在无效应的情况下")
    print("   仍有 **$p\\approx0.0625$** 的概率发生。**这不构成证据**，只能描述为")
    print("   「方向与预测一致」，且**必须**附带本行的零假设概率。")
    print()

    # ---------- ③ 用 B/32 的真实 Δ 散布给一个量级 ----------
    print("### ③ 用 B/32 的真实配对 Δ 估计散布，再折算 L/14 的可检测下限")
    print()
    RES = os.path.join(ROOT, "results")
    conds = {
        "bg ×3 (4,6)": "g6_g6_bg_4to6",
        "bg ×3 (8,10)": "g6_g6_bg_8to10",
        "bg10 ×10 (4,6)": "g6_g6_bgx10_4to6",
        "bg10 ×10 (8,10)": "g6_g6_bgx10_8to10",
    }
    import glob
    import json

    def load_pat(pat):
        out = {}
        for fp in glob.glob(os.path.join(RES, pat + "*.json")):
            d = json.load(open(fp, encoding="utf-8"))
            out[d["seed"]] = d
        return out

    uni = load_pat("g6_g6_uniform_s")
    uni_by_seed = {s: d for s, d in uni.items()}
    print(f"`uniform` 参照：{len(uni)} 次（{sorted(uni)[:3]} …）")
    print()

    def ckavis(d):
        if "cka_vis" in d:
            return np.asarray(d["cka_vis"], dtype=float)
        return np.asarray(d["metrics"]["ckavis"]["profile"], dtype=float)

    print("| 条件 | 区间 | 逐种子 $\\Delta$ 的散度 $sd_\\Delta$（逐层中位） |")
    print("|---|---|---|")
    sds = []
    for name, pat in conds.items():
        if "(4,6)" in name:
            lo, hi = 4, 6
        else:
            lo, hi = 8, 10
        runs = load_pat(pat + "_s")
        seed_list = [s for s in sorted(runs) if s in uni_by_seed]
        if len(seed_list) < 2:
            print(f"| {name} | [{lo},{hi}] | （种子不足） |")
            continue
        D = np.stack([ckavis(runs[s]) - ckavis(uni_by_seed[s]) for s in seed_list])
        sd = D.std(0, ddof=1)
        sds.append(float(np.median(sd)))
        print(f"| {name} | [{lo},{hi}] | {np.median(sd):.5f} |")
    print()
    if sds:
        sd_ref = float(np.median(sds))
        print(f"典型 $sd_\\Delta\\approx$ **{sd_ref:.5f}**（B/32，$n=3$ 估的，本身也只有 2 个自由度）。")
        print()
        print("| 设计 | 乘数 | 可检测的 $|\\overline{\\Delta}|$ 下限 | 相对 B/32 观测到的效应大小 |")
        print("|---|---|---|---|")
        # B/32 观测到的窗口内/外效应量级（§8.6.3b 表）
        obs = 0.0226      # bg ×3 [4,6] 在第 9 层的 Δ，全表最大者
        for label, n in (("B/32 `bg` ($n=3$)", 3), ("**L/14 `bg` ($n=2$)**", 2)):
            floor = mult(n) * sd_ref
            print(f"| {label} | {mult(n):.1f} | **{floor:.4f}** | {floor/obs:.1f}× |")
        print()
        print(f"⇒ B/32 观测到的最大逐层 Δ 约 **{obs:.4f}**；L/14 的 $n=2$ 下限是它的 "
              f"**{mult(2)*sd_ref/obs:.0f} 倍**。")
        print("   即：L/14 的 `bg` **永远不可能**通过阈值化检验，无论真实效应多大——")
        print("   不是「效应不存在」，是「仪器量程够不着」。")
    print()

    # ---------- ③c 严格的 CV 判据（不需要估 sd，无假设） ----------
    print("### ③c 严格的表述：阈值检验要求**种子间变异系数**小到多少")
    print()
    print("检验通过的条件是 $|\\overline{\\Delta}| > \\mathrm{mult}\\cdot sd_\\Delta$，")
    print("两边同除 $|\\overline{\\Delta}|$ ⇒ **$\\mathrm{CV}(\\Delta) < 1/\\mathrm{mult}$**。")
    print("这是**恒等式**，不依赖任何关于 $sd$ 的估计：")
    print()
    print("| 设计 | 乘数 | 通过检验所需的 CV | 含义 |")
    print("|---|---|---|---|")
    for label, n in (("B/32 `bg`/`bg10` ($n=3$)", 3), ("**L/14 `bg` ($n=2$)**", 2),
                     ("B/32 `uniform` ($n=12$)", 12)):
        cv = 1.0 / mult(n)
        if cv < 0.01:
            note = "各种子的 Δ 须**逐位近似相同**"
        elif cv < 0.1:
            note = "各种子的 Δ 须一致到一个百分点的几分之一"
        else:
            note = "各种子的 Δ 允许有四分之一以上的差异"
        print(f"| {label} | {mult(n):.1f} | **{cv*100:.2f}%** | {note} |")
    print()
    # 实测 B/32 的逐层 CV
    print("**实测**（B/32 逐层 $\\Delta$，$n=3$；只统计 $|\\overline{\\Delta}|>10^{-4}$ 的层）：")
    print()
    print("| 条件 | 区间 | 逐层 CV 的中位 | 需要的 CV | 差几倍 |")
    print("|---|---|---|---|---|")
    for name, pat in conds.items():
        lo, hi = (4, 6) if "(4,6)" in name else (8, 10)
        runs = load_pat(pat + "_s")
        seed_list = [s for s in sorted(runs) if s in uni_by_seed]
        if len(seed_list) < 2:
            continue
        D = np.stack([ckavis(runs[s]) - ckavis(uni_by_seed[s]) for s in seed_list])
        mean = D.mean(0)
        sd = D.std(0, ddof=1)
        sel = np.abs(mean) > 1e-4
        if not sel.any():
            continue
        cv_obs = float(np.median((sd[sel] / np.abs(mean[sel]))))
        print(f"| {name} | [{lo},{hi}] | **{cv_obs*100:.1f}%** | {100/mult(3):.2f}% | "
              f"{cv_obs*mult(3):.0f}× |")
    print()
    print("⇒ B/32 的逐层 CV 比阈值检验要求的 CV **大 6–15 倍（约一个数量级）**。")
    print("   **因此 B/32 `bg` 档在 §8.5.2d 的「0/6 不可测」不是关于干预的发现，")
    print("   而是关于 $n$ 的算术结果**——与 §8.5.1h 结论 4 独立互证，")
    print("   且本节的论证不依赖任何 $sd$ 估计。")
    print()

    # ---------- ④ 结论 ----------
    print("=" * 96)
    print("### ④ 预注册的判定纪律（写于数据之前）")
    print("=" * 96)
    print()
    print("1. **阈值化的配对检验在 L/14 的 `bg` 上不适用**"
          f"（$n=2$ ⇒ 乘子 {m2:.0f}）。正文**不得**报告任何"
          "「L/14 `bg` 的 onset 未越过阈值 ⇒ 干预无效」式的推断。")
    print("2. **可报道的量**：① 逐种子的 $\\Delta_k(l)$ 剖面本身（含符号）；"
          "② $\\arg\\max_l\\Delta$（位置对剂量的不敏感性已在 B/32 上验证）；"
          "③ $\\Delta\\equiv0$ 的判定（这是**唯一**阈值无关、且强于符号一致的特例——"
          "数值上精确为 0 代表干预**逐位无效**）。")
    print("3. **必须并列附上零假设概率**：$n=2$ 的「2/2 方向一致」在 H0 下概率 "
          f"**{0.25:.2f}**（两条预测同时 **{0.0625:.3f}**）⇒ 只能写「方向与预测一致」，"
          "**不能**写「证实了预测」。")
    print("4. **跨模型只可比三件量**（§8.5.2c 已定）：`clean` onset 是否 $=l^*$、"
          "`bg` 区间内的**可见局部抬升**、P4 的 $\\Delta/\\sigma$。")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
