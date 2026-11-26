# -*- coding: utf-8 -*-
"""第一梯队 A/B/C 的**数字摘要**——只为"把数字抄进论文"这一步服务。

为什么要有这个脚本（而不是直接用 `analyze_trajectory.py` 的输出）：
2026-10-01 的复核发现，本项目最危险的一类缺陷**不是算错，是抄错**
（跨语料的 `+0.894` 被贴到了"depth 相关性"的标签上，一路进了交付的图与表）。
所以这里把论文里要用到的**每一个**数字都带上它的**完整限定词**
（哪个条件 / 哪个噪声档 / 哪个种子集 / 配对的还是独立的），
并在有配对的地方**同时打印配对差**，不给"看着像就抄"留空间。

`summarize` 一律从 `code/analyze_trajectory.py` 导入 —— **论文口径只有这一个来源**。

用法：
    python -W ignore code\\_tier1_numbers.py > results\\_tier1_numbers.txt
只读 `results/`，不写任何文件。
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

from analyze_trajectory import summarize          # noqa: E402
from make_paper_figs import _traj_runs            # noqa: E402


def _fmt(v, nd=4):
    return f"{v:.{nd}f}"


def _agg(vals):
    a = np.asarray(vals, dtype=float)
    return a.mean(), a.min(), a.max()


def main() -> int:
    runs = _traj_runs()
    if not runs:
        print("没有任何 trajectory 结果。")
        return 0

    clean = {r["seed"]: r for r in runs
             if r["noise"] == 0.0 and not r.get("shuffle_image")}
    txt = {}
    img = {}
    for r in runs:
        if r["noise"] == 0.0:
            continue
        (img if r.get("shuffle_image") else txt).setdefault(
            round(float(r["noise"]), 4), {})[r["seed"]] = r

    print("=" * 100)
    print("第一梯队数字摘要　（每个数字都带限定词；配对的另给配对差）")
    print("=" * 100)
    print(f"  clean 参照：{len(clean)} 个种子 {sorted(clean)}")
    for nu in sorted(txt):
        print(f"  文本侧打乱 {nu:.0%}: {len(txt[nu])} 个种子 {sorted(txt[nu])}")
    for nu in sorted(img):
        print(f"  图像侧打乱 {nu:.0%}: {len(img[nu])} 个种子 {sorted(img[nu])}")

    # ------------------------------------------------------------------ A
    print("\n" + "-" * 100)
    print("[A] 剂量-响应：逐噪声档的**末端**读数（每档 3 档内取 mean / min / max）")
    print("-" * 100)
    levels = [0.0] + sorted(txt)
    hdr = (f"  {'档':>6}{'n':>4}{'end_DXY':>26}{'end_DXX':>26}"
           f"{'r1_i2t':>26}{'self':>26}")
    print(hdr)
    table = {}
    for nu in levels:
        g = clean if nu == 0.0 else txt.get(nu, {})
        if not g:
            continue
        dxy = [r["end_dxy"] for r in g.values()]
        dxx = [r["end_dxx"] for r in g.values()]
        i2t = [r["r1_i2t_end"] for r in g.values()]
        slf = [r["self_end"] for r in g.values()]
        table[nu] = dict(dxy=dxy, dxx=dxx, i2t=i2t, slf=slf)

        def cell(v):
            m, lo, hi = _agg(v)
            return f"{m:>9.4f}[{lo:.4f},{hi:.4f}]"
        print(f"  {nu:>6.0%}{len(g):>4}{cell(dxy):>26}{cell(dxx):>26}"
              f"{cell(i2t):>26}{cell(slf):>26}")

    print("\n  与 clean 的**同种子配对差**（噪声档 − clean；符号逐种子给出）")
    print(f"  {'档':>6}{'n对':>5}{'Δ end_DXY':>12}{'符号':>6}"
          f"{'Δ r1_i2t':>12}{'符号':>6}{'Δ 重心':>10}")
    for nu in sorted(txt):
        g = txt[nu]
        pairs = [(clean[s], g[s]) for s in sorted(g) if s in clean]
        if not pairs:
            continue
        dd = [b["end_dxy"] - a["end_dxy"] for a, b in pairs]
        di = [b["r1_i2t_end"] - a["r1_i2t_end"] for a, b in pairs]
        dc = [b["drift_com"] - a["drift_com"] for a, b in pairs]
        sg = lambda v: "".join("+" if x > 0 else "-" for x in v)
        print(f"  {nu:>6.0%}{len(pairs):>5}{np.mean(dd):>+12.4f}{sg(dd):>6}"
              f"{np.mean(di):>+12.4f}{sg(di):>6}{np.mean(dc):>+10.2f}")

    # ------------------------------------------------------------------ B
    print("\n" + "-" * 100)
    print("[B] 图像侧 vs 文本侧（同一噪声档、同种子配对）")
    print("-" * 100)
    for nu in sorted(set(txt) & set(img)):
        t_, i_ = txt[nu], img[nu]
        pairs = [(s, t_[s], i_[s]) for s in sorted(set(t_) & set(i_))]
        if not pairs:
            print(f"  {nu:.0%}：文本侧与图像侧无共同种子，无法配对")
            continue
        print(f"  噪声 {nu:.0%}，{len(pairs)} 对种子")
        print(f"  {'seed':>10}{'DXY(文本)':>11}{'DXY(图像)':>11}{'Δ':>10}"
              f"{'i2t(文本)':>11}{'i2t(图像)':>11}{'Δ':>10}{'重心Δ':>9}")
        for s, a, b in pairs:
            print(f"  {s:>10}{a['end_dxy']:>11.4f}{b['end_dxy']:>11.4f}"
                  f"{b['end_dxy']-a['end_dxy']:>+10.4f}"
                  f"{a['r1_i2t_end']:>11.4f}{b['r1_i2t_end']:>11.4f}"
                  f"{b['r1_i2t_end']-a['r1_i2t_end']:>+10.4f}"
                  f"{b['drift_com']-a['drift_com']:>+9.2f}")
        dd = [b["end_dxy"] - a["end_dxy"] for _, a, b in pairs]
        print(f"  平均 Δ end_DXY = {np.mean(dd):+.4f}"
              f"（符号 {''.join('+' if x>0 else '-' for x in dd)}，{len(dd)} 对）")

    # ------------------------------------------------------------------ C
    print("\n" + "-" * 100)
    print("[C] 质心移：D_XX 重心 − D_XY 重心（层）。逐条件逐种子。")
    print("-" * 100)
    from scipy import stats as st

    def gaps(g):
        return {s: r["drift_com_dxx"] - r["drift_com"] for s, r in g.items()}
    gc = gaps(clean)
    if gc:
        v = list(gc.values())
        print(f"  clean　　n={len(v)}　逐种子 {[round(x,2) for x in v]}"
              f"　均值 {np.mean(v):+.3f} 层　sd {np.std(v, ddof=1):.3f}")
    for nu in sorted(txt):
        gn = gaps(txt[nu])
        v = list(gn.values())
        print(f"  noise{nu:.0%}　 n={len(v)}　逐种子 {[round(x,2) for x in v]}"
              f"　均值 {np.mean(v):+.3f} 层　sd {np.std(v, ddof=1):.3f}")
    for nu in sorted(txt):
        gn = gaps(txt[nu])
        com = [(s, clean[s]["drift_com"], gn_s) for s, gn_s in gn.items()
               if s in clean]
        if len(com) >= 2:
            a = [clean[s]["drift_com"] for s, _, _ in com]
            b = [txt[nu][s]["drift_com"] for s, _, _ in com]
            t, p = st.ttest_rel(b, a)
            d = np.array(b) - np.array(a)
            # 组内波动只用本次配对的两个条件
            sd_in = np.mean([np.std([clean[s]["drift_com"] for s in gn if s in clean],
                                    ddof=1),
                             np.std([txt[nu][s]["drift_com"] for s in gn
                                     if s in clean], ddof=1)])
            print(f"  重心位移 noise{nu:.0%} − clean：{d.mean():+.3f} ± "
                  f"{d.std(ddof=1):.3f} 层　t = {t:+.2f}　p = {p:.4f}　"
                  f"符号 {''.join('+' if x>0 else '-' for x in d)}（{len(d)} 对）"
                  f"　位移/种内波动 = {abs(d.mean())/sd_in:.1f}×")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
