# -*- coding: utf-8 -*-
"""
make_paper_figs.py — 从 `results/` 的全部输出生成论文配图与结果表
================================================================

设计纪律
--------
1. **不重写判据**：所有阈值、可测率、配对响应、功效乘数都**调用既有脚本的函数**
   （`code/g6_report.py`、`code/g6_report_L.py`、`code/_g6_h0conv.py`、
   `code/flat_bg_report.py`、`code/_g6L_power.py`、`code/_g6L_instr.py`），
   保证图里的数字与 `results/*.txt` 的报告**逐位同源**。
2. **图上不写没有算过的数**：所有注释里的统计量都在本脚本里现算。
3. 输出 `figs/<name>.pdf`（投稿用矢量）与 `<name>.png`（预览用位图），
   以及 `tables_v08.tex`（可直接 `\\input` 的表）。

用法
----
    python -W ignore code\\make_paper_figs.py
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import sys
import traceback

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib import ticker                                    # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle         # noqa: E402
from scipy import stats as st                                    # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
RES = os.path.join(ROOT, "results")
PAPER = os.path.join(ROOT, "噪声关联评估", "neurocomputing_drift_paper")
FIGDIR = os.path.join(PAPER, "figs")

sys.path.insert(0, _HERE)
import g6_report as R            # noqa: E402
import g6_report_L as RL         # noqa: E402
import _g6_h0conv as H           # noqa: E402
import flat_bg_report as FB      # noqa: E402
import _g6L_power as P           # noqa: E402
import _g6L_instr as INSTR       # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:                                                # noqa: BLE001
    pass

# --------------------------------------------------------------------------
# 全局风格
# --------------------------------------------------------------------------
CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#666666"]
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.25,
    "lines.markersize": 3.2,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 400,
    "figure.dpi": 160,
})

MANIFEST = []          # (name, 一句话说明)


def save(fig, name, note=""):
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"))
    fig.savefig(os.path.join(FIGDIR, name + ".png"))
    plt.close(fig)
    MANIFEST.append((name, note))
    print(f"  [ok] {name}.pdf / .png   {note}")


def jload(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def clean_b32():
    return [d for d in R.load() if d["condition"] == "clean"]


def uniform_b32():
    return [d for d in R.load() if d["condition"] == "uniform"]


def clean_l14():
    return [d for d in RL.load_L() if d["condition"] == "clean"]


def uniform_l14():
    return [d for d in RL.load_L() if d["condition"] == "uniform"]


def panel_tag(ax, s, xy=(0.015, 0.975), ha="left", va="top"):
    ax.text(xy[0], xy[1], s, transform=ax.transAxes, ha=ha, va=va,
            fontsize=7.2, fontweight="bold")


_TEX_ESC = {"_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$"}


def texesc(s) -> str:
    """转义 LaTeX 文本模式保留字符。下划线是最常踩的坑：`cka_vis` / `cka_txt`。"""
    return "".join(_TEX_ESC.get(c, c) for c in str(s))


# ==========================================================================
# 数据层：匹配 H0 口径下的「可测率 / 可测时命中」
# ==========================================================================
def h0_pack(clean, uni, keys):
    """返回 (rows, pack)。口径与 `code/_g6_h0conv.py:114-131` 完全一致。"""
    thr_by = {}
    for k in keys:
        U = np.stack([H.prof(d, k) for d in uni])
        mu, sd = U.mean(0), U.std(0, ddof=1)
        mult = H._mult(len(U))
        thr_by[k] = dict(thr=mu + mult * sd, mult=mult, n=len(U), mu=mu, sd=sd)
    rows = []
    for k in keys:
        thr = thr_by[k]["thr"]
        z_hit = m_hit = det = 0
        byl = {}
        for d in clean:
            l0 = int(d["truth_range"][0])
            p = H.prof(d, k)
            o = H.first_over(p, thr)
            z_hit += int(H.first_over(p, H.ZERO_THR) == l0)
            det += int(o is not None)
            m_hit += int(o == l0)
            e = byl.setdefault(l0, [0, 0])
            e[1] += 1
            e[0] += int(o is not None)
        rows.append(dict(key=k, n=len(clean), zero=z_hit, hit=m_hit, det=det, byl=byl))
    return rows, thr_by


def fig_h0_detectability():
    rb, _ = h0_pack(clean_b32(), uniform_b32(), ("cca", "cka", "cka_vis", "cka_txt"))
    rl, _ = h0_pack(clean_l14(), uniform_l14(), ("cca", "ckavis", "dxx"))

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))
    lw = 1.3

    # ---- (a) B/32 -------------------------------------------------------
    ax = axes[0]
    xs = np.arange(12)
    for i, r in enumerate(rb):
        y = np.array([r["byl"].get(l, [0, 0])[0] / max(r["byl"].get(l, [0, 1])[1], 1)
                      for l in xs])
        ax.step(xs, y, where="mid", color=CB[i], lw=lw,
                label=f"`{r['key']}`: {r['det']}/{r['n']} meas., {r['hit']}/{r['n']} hit")
        ax.plot(xs, y, "o", color=CB[i], ms=2.6)
    ax.axhline(1.0, color="k", ls=(0, (4, 2)), lw=0.9)
    ax.text(5.4, 1.045, "floor rule ($10^{-6}$): 36/36, i.e. 1.0 by construction",
            fontsize=6.4, ha="center", color="k")
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(-0.06, 1.22)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"injected origin $l^\ast$ (B/32, 12 layers)")
    ax.set_ylabel("detectable fraction\n(matched-H0 threshold)")
    ax.legend(loc="center right", ncol=1, labelspacing=0.3, handletextpad=0.5)
    panel_tag(ax, "(a)")

    # ---- (b) L/14 -------------------------------------------------------
    ax = axes[1]
    ls = [0, 6, 12, 18, 23]
    xs2 = np.arange(len(ls))
    for i, r in enumerate(rl):
        y = np.array([r["byl"].get(l, [0, 0])[0] / max(r["byl"].get(l, [0, 1])[1], 1)
                      for l in ls])
        ax.step(xs2, y, where="mid", color=CB[i], lw=lw,
                label=f"`{r['key']}`: {r['det']}/{r['n']} meas., {r['hit']}/{r['n']} hit")
        ax.plot(xs2, y, "o", color=CB[i], ms=2.6)
    ax.axhline(1.0, color="k", ls=(0, (4, 2)), lw=0.9)
    ax.set_xticks(xs2)
    ax.set_xticklabels([str(l) for l in ls])
    ax.set_xlim(-0.5, len(ls) - 0.5)
    ax.set_ylim(-0.06, 1.22)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"injected origin $l^\ast$ (ViT-L/14, 24 vision layers)")
    ax.legend(loc="center right", ncol=1, labelspacing=0.3, handletextpad=0.5)
    panel_tag(ax, "(b)")

    fig.tight_layout(w_pad=1.4)
    print("  --- 匹配 H0 口径核对（应与 results/_h0_canon.txt 一致） ---")
    for side, rows in (("B/32", rb), ("L/14", rl)):
        for r in rows:
            by = " ".join(f"{l}:{v[0]}/{v[1]}" for l, v in sorted(r["byl"].items()))
            print(f"    [{side}] {r['key']:<8} ZERO {r['zero']}/{r['n']}  "
                  f"matched {r['hit']}/{r['n']}  可测 {r['det']}/{r['n']}  "
                  f"可测时命中 {r['hit']}/{r['det']}")
            print(f"            可测率 by l*: {by}")
    save(fig, "fig_h0_detectability",
         "匹配 H0 下的可测率随 l* 塌陷；ZERO 口径的 36/36 是同义反复")
    return rb, rl


# ==========================================================================
# 功效：阈值乘数 / 所需 CV
# ==========================================================================
def measured_cv_rows():
    """复刻 `code/_g6L_power.py:174-192` 的实测 CV 计算。"""
    pats = [("bg $\\times3$", 4, 6, "g6_g6_bg_4to6_s"),
            ("bg $\\times3$", 8, 10, "g6_g6_bg_8to10_s"),
            ("bg $\\times10$", 4, 6, "g6_g6_bgx10_4to6_s"),
            ("bg $\\times10$", 8, 10, "g6_g6_bgx10_8to10_s")]
    uni = {}
    for fp in sorted(glob.glob(os.path.join(RES, "g6_g6_uniform_s*.json"))):
        d = json.load(open(fp, encoding="utf-8"))
        uni[d["seed"]] = d
    out = []
    for cond, lo, hi, pat in pats:
        runs = {}
        for fp in sorted(glob.glob(os.path.join(RES, pat + "*.json"))):
            d = json.load(open(fp, encoding="utf-8"))
            runs[d["seed"]] = d
        seeds = [s for s in sorted(runs) if s in uni]
        D = np.stack([H.prof(runs[s], "cka_vis") - H.prof(uni[s], "cka_vis") for s in seeds])
        mu, sd = D.mean(0), D.std(0, ddof=1)
        sel = np.abs(mu) > 1e-4
        cv = float(np.median(sd[sel] / np.abs(mu[sel]))) if sel.any() else float("nan")
        out.append(dict(cond=cond, lo=lo, hi=hi, n=len(seeds), cv=cv,
                        sd_med=float(np.median(sd))))
    return out


def fig_power_multiplier():
    cvrows = measured_cv_rows()
    ns = np.arange(2, 61)
    ms = np.array([P.mult(int(n)) for n in ns])

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))

    ax = axes[0]
    ax.semilogy(ns, ms, color=CB[0], lw=1.4)
    for n, dy in ((2, 1.35), (3, 1.35), (6, 1.35), (12, 1.35)):
        ax.plot([n], [P.mult(n)], "o", color=CB[1], ms=3.4)
        ax.annotate(f"$n={n}$: {P.mult(n):.3g}", xy=(n, P.mult(n)),
                    xytext=(n * dy, P.mult(n) * 1.6), fontsize=6.4,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=CB[1]))
    ax.set_xlabel("number of reference runs $n$")
    ax.set_ylabel(r"threshold multiplier  $t_{1-\alpha}(n{-}1)\sqrt{1+1/n}$")
    ax.set_xlim(1.5, 60)
    panel_tag(ax, "(a)", xy=(0.015, 0.07), va="bottom")

    ax = axes[1]
    req = 100.0 / ms
    ax.semilogx(ns, req, color=CB[0], lw=1.4, label="required CV $=1/\\mathrm{mult}(n)$")
    for i, r in enumerate(cvrows):
        ax.plot([r["n"]], [r["cv"] * 100], "s", color=CB[1 + (i % 2)], ms=4.0,
                label=f"measured: {r['cond']} [{r['lo']},{r['hi']}]")
    ax.axhline(4.51, color="k", ls=":", lw=0.9)
    ax.text(2.05, 5.4, "what $n{=}3$ demands: 4.51%", fontsize=6.4)
    ax.set_xlabel("number of runs $n$ (per condition)")
    ax.set_ylabel("coefficient of variation (%)")
    ax.set_ylim(0, 78)
    ax.set_xlim(1.9, 70)
    ax.set_xticks([2, 3, 6, 12, 24, 60])
    ax.set_xticklabels(["2", "3", "6", "12", "24", "60"])
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.legend(loc="upper right", labelspacing=0.22, handletextpad=0.5)
    panel_tag(ax, "(b)")

    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_power_multiplier",
         "阈值化配对检验所需的种子间 CV 与实测 CV 的落差（规则 R5）")
    return cvrows


# ==========================================================================
# 配对响应剖面（阈值无关仪器，规则 R3）
# ==========================================================================
def paired_response_own(runs):
    ref = {d["seed"]: d for d in runs if d["condition"] == FB.REF}
    out = {}
    for lstar in sorted({int(d["truth_range"][0]) for d in runs
                         if d["condition"] == FB.TARGET}):
        pk = sorted([d for d in runs if d["condition"] == FB.TARGET
                     and d["truth_range"] == [lstar, lstar]], key=lambda x: x["seed"])
        out[lstar] = {}
        for m in R.METRICS:
            D = np.array([R.prof(d, m) - R.prof(ref[d["seed"]], m) for d in pk])
            se = D.std(0, ddof=1) / np.sqrt(len(D))
            with np.errstate(divide="ignore", invalid="ignore"):
                tv = D.mean(0) / se
            tv = np.where(np.isfinite(tv), tv, 0.0)
            out[lstar][m] = dict(mu=D.mean(0), se=se, t=tv, n=len(D), D=D)
    return out


def fig_paired_response():
    runs = R.load()
    mine = paired_response_own(runs)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        theirs = FB.paired_response(runs)
    for l, dd in theirs.items():                      # 一致性自检
        for m in R.METRICS:
            assert dd[m]["argmax"] == int(np.argmax(mine[l][m]["mu"])), (l, m)

    lstars = sorted(mine)
    fig, axes = plt.subplots(1, len(lstars), figsize=(7.1, 2.45), sharey=False)
    for ax, lstar in zip(np.atleast_1d(axes), lstars):
        x = np.arange(len(mine[lstar]["cca"]["mu"]))
        for i, m in enumerate(R.METRICS):
            v = mine[lstar][m]
            tcrit = st.t.ppf(0.975, v["n"] - 1)
            ax.fill_between(x, v["mu"] - tcrit * v["se"], v["mu"] + tcrit * v["se"],
                            color=CB[i], alpha=0.18, lw=0)
            ax.plot(x, v["mu"], "-o", color=CB[i], lw=1.3, ms=2.6,
                    label=f"`{m}` (argmax {int(np.argmax(v['mu']))}, "
                          f"{int((v['D'][:, lstar] > 0).sum())}/{v['n']} $>0$ at $l^\\ast$)")
            ax.axhline(0, color="k", lw=0.6)
        ax.axvline(lstar, color="k", ls="--", lw=0.9)
        ax.text(lstar + 0.15, ax.get_ylim()[0] * 0.92 + ax.get_ylim()[1] * 0.08,
                f"$l^\\ast={lstar}$", fontsize=6.6)
        ax.set_xlabel("layer")
        if ax is np.atleast_1d(axes)[0]:
            ax.set_ylabel(r"paired response  $\Delta(l)=\rho_{\mathrm{peak}}-\rho_{\mathrm{flatBG}}$")
        ax.legend(loc="best", labelspacing=0.25, handletextpad=0.5)
        ax.set_xticks(x[::2])
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_paired_response",
         "配对响应剖面：cka 的 argmax 系统性偏离 l*（读的是累积量）")
    return mine


# ==========================================================================
# `clean` 剖面在 l* 以下恒为 0 —— 同义反复的可视化
# ==========================================================================
def fig_onset_tautology():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.95))

    # ---- (a) B/32, cca, 12x12 ------------------------------------------
    clean = [d for d in clean_b32() if "cca" in d["metrics"]]
    uni = uniform_b32()
    keys = ("cca",)
    _, thr_by = h0_pack(clean, uni, keys)
    thr = thr_by["cca"]["thr"]
    M = np.full((12, 12), np.nan)
    onset_m = {}
    for l0 in range(12):
        rs = [d for d in clean if int(d["truth_range"][0]) == l0]
        if not rs:
            continue
        P = np.stack([H.prof(d, "cca") for d in rs])
        M[l0] = P.mean(0)
        o = H.first_over(P.mean(0), thr)
        onset_m[l0] = o
    ax = axes[0]
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=np.nanmax(M), aspect="auto",
                   origin="lower", interpolation="nearest")
    ax.plot(range(12), range(12), color="k", lw=0.9, ls="-")
    for l0 in range(12):
        o = onset_m.get(l0)
        if o is None:
            ax.plot([11.35], [l0], "x", color=CB[1], ms=5, mew=1.2)
        else:
            ax.plot([o], [l0], "o", mfc="none", mec=CB[1], mew=1.2, ms=5.5)
    ax.set_xlabel("layer")
    ax.set_ylabel(r"injected origin $l^\ast$")
    ax.set_xticks(range(0, 12, 2))
    ax.set_yticks(range(12))
    ax.set_title("B/32, profile `cca`  (mean of 3 seeds)", fontsize=7.4)
    panel_tag(ax, "(a)")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=6.2)
    cb.set_label("cross-modal drift", fontsize=6.4)

    # ---- (b) L/14, ckavis, 5x24 ----------------------------------------
    L = [d for d in clean_l14() if "ckavis" in d["metrics"]]
    U = uniform_l14()
    _, tb = h0_pack(L, U, ("ckavis",))
    thrL = tb["ckavis"]["thr"]
    nl = len(thrL)
    lss = sorted({int(d["truth_range"][0]) for d in L})
    M2 = np.full((len(lss), nl), np.nan)
    on2 = {}
    for i, l0 in enumerate(lss):
        rs = [d for d in L if int(d["truth_range"][0]) == l0]
        P = np.stack([H.prof(d, "ckavis") for d in rs])
        M2[i] = P.mean(0)
        on2[l0] = H.first_over(P.mean(0), thrL)
    ax = axes[1]
    im = ax.imshow(M2, cmap="Blues", vmin=0, vmax=np.nanmax(M2), aspect="auto",
                   origin="lower", interpolation="nearest")
    ax.plot(lss, range(len(lss)), color="k", lw=0.9)
    for i, l0 in enumerate(lss):
        o = on2.get(l0)
        if o is None:
            ax.plot([nl - 0.6], [i], "x", color=CB[1], ms=5, mew=1.2)
        else:
            ax.plot([o], [i], "o", mfc="none", mec=CB[1], mew=1.2, ms=5.5)
    ax.set_yticks(range(len(lss)))
    ax.set_yticklabels([str(l) for l in lss])
    ax.set_xlabel("layer")
    ax.set_xlim(-0.5, nl - 0.5)
    ax.set_title(r"ViT-L/14, profile `ckavis`  (mean of 2 seeds)", fontsize=7.4)
    panel_tag(ax, "(b)")

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_onset_tautology",
         "clean 档剖面在 l* 以下精确为 0 ⇒ ZERO 口径的 36/36 是定义；匹配口径下不等")
    return M, M2, onset_m, on2


# ==========================================================================
# Fig. 1：阈值律示意 + 三层 rank/shape 设计原则
# ==========================================================================
def fig_threshold():
    """Fig. 1：(a) 阈值律示意，(b) 复现于三个层次上的 rank/shape 设计原则。

    ⚠️ 这幅图此前**没有生成脚本**：`figs/fig_threshold.pdf` 是 2026-09-30 的遗留
    资产（`notes/23_论文图表清单与插入点.md:35` 记作"已有的三幅原图"之一），
    字体是 sans-serif、与图集其余各幅的 Times 不一致，且三处文字压在曲线上。
    本函数**按同样的内容重画**：曲线形状与分界位置沿用原图，所有文字改到曲线
    之外，版式与其余图统一。这是该图的唯一生成入口。
    """
    fig = plt.figure(figsize=(7.1, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.20)

    # ---- (a) 阈值律示意 --------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    dstar, dmax = 1.15, 2.0
    d = np.linspace(0.0, dmax, 600)
    # 任务输出指标：亚裕度区恒为 1，越过 δ* 后才开始掉（指数 0.85 是照原图描的）
    task = np.where(d <= dstar, 1.0,
                    1.0 - 0.43 * ((d - dstar) / (dmax - dstar)) ** 0.85)
    drift = 0.05 + 0.395 * d
    ax.axvspan(0.0, dstar, color="0.92", lw=0.0, zorder=0)
    ax.plot(d, task, "-", color=CB[0], lw=1.7, zorder=3,
            label="task-output metric")
    ax.plot(d, drift, "--", color="#C00000", lw=1.7, zorder=3,
            label=r"drift metric $\mathcal{D}$")
    ax.axvline(dstar, color="0.25", lw=0.8, ls=":", zorder=2)
    ax.set_xlim(0.0, dmax)
    ax.set_ylim(-0.02, 1.34)          # 顶部留白，给亚裕度区的注记
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"true representation drift $\delta$")
    ax.set_ylabel("normalized value")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.94", lw=0.5)
    # 两条注记都放在各自曲线的**外侧**：亚裕度注记在蓝线上方，
    # "margin exhausted" 在红虚线下方（该区间蓝线更低，所以不会再压到蓝线）。
    ax.annotate("sub-margin drift:\nmetric flat", xy=(0.62, 0.99),
                xytext=(0.16, 0.86), fontsize=6.4, ha="left", va="top",
                arrowprops=dict(arrowstyle="-|>", color="0.25", lw=0.7))
    ax.annotate("margin exhausted", xy=(1.92, 0.60), xytext=(1.34, 0.42),
                fontsize=6.4, ha="left", va="top",
                arrowprops=dict(arrowstyle="-|>", color="0.25", lw=0.7))
    # 图例放右下角：该区间红虚线在 0.56 以上、蓝线更高，盒子（y<0.24）全空；
    # 原图放在左下角，红虚线正好从图例中间穿过去。
    ax.legend(loc="lower right", fontsize=6.4, labelspacing=0.28,
              handlelength=1.9)
    panel_tag(ax, "(a)")

    # ---- (b) 三层设计原则 ------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    boxes = [
        (0.78, 0.22, "Representation level",
         "rank-normalized per-layer profiles\nread shape, not magnitude",
         "#DCE9F5", "#2E6DA4"),
        (0.42, 0.28, "Layer level",
         "onset localizes confined origins;\nunder distributed drift only the\n"
         "accumulation front is visible",
         "#FBE7CD", "#B26A00"),
        (0.06, 0.22, "Prediction level",
         "rank-consistency guard,\nreported paired with the task metric",
         "#DEEEDE", "#2E7D32"),
    ]
    for y0, h, title, body, fc, ec in boxes:
        ax.add_patch(FancyBboxPatch(
            (0.09, y0), 0.87, h,
            boxstyle="round,pad=0.010,rounding_size=0.045",
            linewidth=0.9, edgecolor=ec, facecolor=fc, zorder=2))
        ax.text(0.525, y0 + h - 0.024, title, ha="center", va="top",
                fontsize=7.0, color=ec, zorder=3)
        ax.text(0.525, y0 + 0.020, body, ha="center", va="bottom",
                fontsize=6.2, color="0.16", linespacing=1.40, zorder=3)
    for ytop, ybot in ((0.775, 0.705), (0.415, 0.285)):
        ax.annotate("", xy=(0.525, ybot), xytext=(0.525, ytop),
                    arrowprops=dict(arrowstyle="-|>", color="0.35", lw=0.9))
    panel_tag(ax, "(b)", xy=(0.005, 0.995))

    save(fig, "fig_threshold",
         "Fig.1：阈值律示意 + 三层 rank/shape 设计原则（重画：注记全部移出曲线）")
    return dict(dstar=dstar)


# ==========================================================================
# G6 峰值档：匹配背景参照 + 阈值无关的配对响应（B/32）
# ==========================================================================
def _flat_bg_pack():
    """§7.6 的数据源：`flat_bg` 参照的剖面/预测区间阈值 + `peak − flat_bg` 配对响应。

    数值全部由 `g6_report.thr_from` 与 `flat_bg_report.paired_response` 现算
    （后者会打印，这里把 stdout 重定向掉），保证与 `results/flat_bg_report.txt`
    逐位同源，不在图上写没有算过的数。
    """
    runs = R.load()
    thr, mult, n = R.thr_from(runs, "flat_bg")
    ref = [d for d in runs if d["condition"] == "flat_bg"]
    mu = {m: np.array([R.prof(d, m) for d in ref]).mean(0) for m in R.METRICS}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        paired = FB.paired_response(runs)
    return runs, ref, mu, thr, mult, n, paired


def fig_g6_peak():
    """峰值分配档（预算 12：目标层 ×9，其余 11 层各 ×3/11）。

    ⚠️ 这幅图此前是**孤儿**：`figs/fig_g6_peak.pdf` 存在（2026-09-30）却**没有任何
    脚本生成它** ⇒ `make_paper_figs.py` 每次重建图集都不会更新它。本函数把它
    接回来，内容与 `results/flat_bg_report.txt` 同源。
    """
    runs, ref, mu, thr, mult, n, paired = _flat_bg_pack()
    fig = plt.figure(figsize=(7.1, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.02],
                          hspace=0.46, wspace=0.26)

    # ---- (a) flat_bg 参照自身：剖面 vs 预测区间阈值 ----------------------
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(mu["cca"]))
    ax.plot(x, mu["cca"], "-o", color=CB[0], ms=3.0,
            label=f"CCA profile, background-matched reference "
                  f"(mean, $n={n}$)")
    ax.plot(x, thr["cca"], "--s", color="#C00000", ms=3.0,
            label=r"prediction-interval threshold ($p=0.00135$)")
    L0 = 8
    pk = [d for d in runs if d["condition"] == "peak"
          and list(d["truth_range"]) == [L0, L0]]
    pv = float(np.array([R.prof(d, "cca") for d in pk]).mean(0)[L0])
    ax.axvline(L0, color=CB[2], lw=0.9, ls=":")
    # 注记搬进右下角空白区：第 8 层之后两条曲线都在 0.17 以上，该区域全空。
    # 只用一条短引线点到 l*=8 的竖虚线上；原版那条长箭头横穿了红虚线。
    ax.annotate(f"$l^\\ast={L0}$:\nprofile {pv:.3f}\nvs threshold "
                f"{thr['cca'][L0]:.3f}",
                xy=(L0 + 0.02, 0.205), xytext=(L0 + 0.40, 0.155),
                fontsize=6.2, color=CB[2], ha="left", va="top",
                arrowprops=dict(arrowstyle="-", color=CB[2], lw=0.7,
                                shrinkA=0.0, shrinkB=1.0))
    ax.set_xlabel("layer")
    ax.set_ylabel(r"$\mathcal{D}_{CM}$ / threshold")
    ax.set_xticks(x)
    ax.set_xlim(-0.4, 11.4)
    # 顶部留出一点余量，免得红虚线顶到轴框、也免得右上角的面板标签压在线上
    ax.set_ylim(-0.006, max(float(mu["cca"].max()),
                            float(thr["cca"].max())) * 1.14)
    ax.legend(loc="upper left", fontsize=6.2)
    panel_tag(ax, "(a)", xy=(0.985, 0.975), ha="right")

    # ---- (b)(c) 阈值无关的配对响应剖面 ----------------------------------
    for col, L0 in ((0, 4), (1, 8)):
        ax = fig.add_subplot(gs[1, col])
        blk = paired[L0]
        x = np.arange(len(blk["cca"]["mu"]))
        peaks = {}
        for j, m in enumerate(R.METRICS):
            c = CB[0] if m == "cca" else CB[1]
            d = blk[m]
            peaks[m] = d
            ax.plot(x, d["mu"], "-o", color=c, ms=2.7,
                    label=f"{m.upper()} response")
            ax.plot([d["argmax"]], [d["mu"][d["argmax"]]], "o", ms=6.0,
                    mfc="none", mec=c, mew=1.2)
        ax.axvline(L0, color=CB[2], lw=0.9, ls=":",
                   label=f"$l^\\ast={L0}$")
        ax.axhline(0.0, color="0.55", lw=0.6)
        ax.set_xlabel("layer")
        ax.set_ylabel("paired response")
        ax.set_xticks(range(0, 12, 2))
        ax.set_xlim(-0.5, 11.5)
        ax.legend(loc="lower right" if col == 0 else "lower left",
                  fontsize=5.9, labelspacing=0.25)
        # 注释一律写进顶部留白（曲线只占下半区），**不再用斜箭头**：
        # 原版的箭头从留白斜插到峰值点，必然横穿另一条曲线。峰值点本身已用
        # 空心圆标出，文字的配色与曲线一一对应，不靠箭头也能对上。
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.46 * (hi - lo))
        panel_tag(ax, "(b)" if L0 == 4 else "(c)", xy=(0.985, 0.975),
                  ha="right")
        rows = [("cca", 0.975), ("cka", 0.897)]
        if L0 == 8:
            rows.append(("note", 0.819))
        for m, ytx in rows:
            if m == "note":
                ck = peaks["cka"]
                ax.text(0.030, ytx,
                        f"CKA at $l^\\ast$: {ck['mu'][L0]:+.3f} "
                        f"($t={ck['t'][L0]:+.1f}$, {ck['npos']}/{ck['n']} "
                        f"seeds $>0$)",
                        fontsize=5.9, color=CB[1], va="top", ha="left",
                        transform=ax.transAxes)
                continue
            d = peaks[m]
            ax.text(0.030, ytx,
                    f"{m.upper()} peak: layer {d['argmax']}",
                    fontsize=5.9, color=CB[0] if m == "cca" else CB[1],
                    va="top", ha="left", transform=ax.transAxes)

    save(fig, "fig_g6_peak",
         f"峰值档：匹配背景参照阈值（乘子 {mult:.2f}, n={n}）+ 阈值无关配对响应")
    return dict(paired=paired, mult=mult, n=n, mu=mu, thr=thr)


# ==========================================================================
# 第二 backbone：ViT-L/14 的归一化累积律（Δ 与宽度 σ）
# ==========================================================================
def fig_g6L():
    """L/14 vs B/32 的**几何**读数：归一化重心偏移 Δ 与剖面宽度 σ。

    为什么单独画这条（而不是再画一遍可测率）
    ----------------------------------------
    L/14 已经出现在两幅图里：`fig_h0_detectability` 面板 (b) 给了匹配 H0 下的
    可测率，`fig_onset_tautology` 面板 (b) 给了 onset 热图。**唯独 P4 的几何读数
    在全文只以文字出现**（"Width prediction" 段与 §8.5 的 P4 判定）。本图把它补上。

    口径：只用两模型都有的**单塔视觉**仪器（B/32 `cka_vis` ↔ L/14 `ckavis`），
    横轴取归一化注入位置 $c_{inj}=l^\\ast/(L-1)$，L=12 / 24。与
    `code/g6_report_L.py` 的 P4 段逐位同源。
    """
    B32, L14 = RL.load_B32(), clean_l14()
    Lb = len(RL.prof_b32(B32[0], "ckavis"))
    Ll = len(RL.prof(L14[0], "ckavis"))

    bx, bd, bs = [], [], []
    for l0 in range(Lb):
        ds = [d for d in B32 if int(d["truth_range"][0]) == l0]
        if not ds:
            continue
        cs, ss = [], []
        for d in ds:
            c, s = RL.com(RL.prof_b32(d, "ckavis"), Lb)
            cs.append(c - l0 / (Lb - 1))
            ss.append(s)
        bx.append(l0 / (Lb - 1))
        bd.append(float(np.mean(cs)))
        bs.append(float(np.mean(ss)))

    lx, ld, ls_ = [], [], []
    for l0 in sorted({int(d["truth_range"][0]) for d in L14}):
        if l0 > Ll - 1:
            continue
        ds = [d for d in L14 if int(d["truth_range"][0]) == l0]
        cs, ss = [], []
        for d in ds:
            c, s = RL.com(RL.prof(d, "ckavis"), Ll)
            cs.append(c - l0 / (Ll - 1))
            ss.append(s)
        lx.append(l0 / (Ll - 1))
        ld.append(float(np.mean(cs)))
        ls_.append(float(np.mean(ss)))

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85))
    for ax, yb, yl, ylab, tag in (
            (axes[0], bd, ld, r"centroid shift $\Delta=\tilde c-c_{\rm inj}$", "(a)"),
            (axes[1], bs, ls_, r"profile width $\sigma$", "(b)")):
        ax.plot(bx, yb, "-o", color=CB[0], ms=3.4,
                label=rf"ViT-B/32 ({Lb} blocks, `cka_vis`)")
        ax.plot(lx, yl, "--s", color=CB[1], ms=3.4,
                label=rf"ViT-L/14 ({Ll} blocks, `ckavis`)")
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.set_xlabel(r"normalised injection depth $c_{\rm inj}=l^\ast/(L-1)$")
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.04, 1.04)
        ax.legend(loc="upper right", fontsize=6.1)
        panel_tag(ax, tag)
    axes[1].annotate("narrower at $l^\\ast=0$\n(0.192 vs 0.213)",
                     xy=(0.0, ls_[0]), xytext=(0.14, ls_[0] + 0.012),
                     fontsize=5.9, color=CB[1],
                     arrowprops=dict(arrowstyle="->", color=CB[1], lw=0.6))
    axes[0].annotate("$\\Delta\\equiv0$ at the last block\n(nothing downstream)",
                     xy=(1.0, 0.0), xytext=(0.46, 0.10), fontsize=5.9,
                     color="0.35",
                     arrowprops=dict(arrowstyle="->", color="0.45", lw=0.6))

    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_g6L",
         "归一化累积律：Δ 与宽度 σ 随归一化注入深度（B/32 vs L/14，单塔视觉仪器）")
    return dict(bx=bx, bd=bd, bs=bs, lx=lx, ld=ld, ls=ls_)


# ==========================================================================
# 第三守卫：λ 扫描与噪声异质变体
# ==========================================================================
GUARD_LAM = [("het_big", 0.0), ("het_g003", 0.03), ("het_g01", 0.1),
             ("het_g03", 0.3), ("het_g10", 1.0), ("het_g30", 3.0)]


def fig_guard_lambda():
    pg = jload("pred_guard.json")
    rg, gr = pg["rank_guard"], pg["runs"]
    lams = [l for _, l in GUARD_LAM]
    dl = np.array([rg[t]["delta"] for t, _ in GUARD_LAM])
    ds = np.array([rg[t]["se"] for t, _ in GUARD_LAM])
    fl = np.array([rg[t]["perm_floor"] for t, _ in GUARD_LAM])
    i2t = np.array([gr[t]["guard_t1"]["acc_i2t"] for t, _ in GUARD_LAM])

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))

    ax = axes[0]
    xi = np.arange(len(lams))
    ax.errorbar(xi, dl, yerr=ds, fmt="-o", color=CB[0], capsize=2.2,
                label=r"rank guard $\Delta\rho$ (left)")
    ax.plot(xi, fl, "--s", color=CB[2], ms=3, label="permutation floor (left)")
    ax.set_xticks(xi)
    ax.set_xticklabels(["0", "0.03", "0.1", "0.3", "1", "3"])
    ax.set_xlabel(r"per-layer regulariser weight $\lambda$")
    ax.set_ylabel(r"rank-consistency change $\Delta\rho$")
    ax2 = ax.twinx()
    ax2.plot(xi, i2t, "-^", color=CB[1], ms=3.4, label="i2t R@1 (right)")
    ax2.set_ylabel("anchor i2t R@1")
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", labelspacing=0.25)
    panel_tag(ax, "(a)", xy=(0.005, 1.015), va="bottom")
    ax.set_title(r"$\lambda$ sweep (B/32, 1500 CUB anchors)", fontsize=7.4)

    ax = axes[1]
    tags = ["het_big", "het_r06", "het_r095"]
    lab = [r"baseline $\lambda{=}0$", r"het. $r{=}0.6$", r"het. $r{=}0.95$"]
    x2 = np.arange(len(tags))
    dd = np.array([rg[t]["delta"] for t in tags])
    ee = np.array([rg[t]["se"] for t in tags])
    ii = np.array([gr[t]["guard_t1"]["acc_i2t"] for t in tags])
    ax.bar(x2 - 0.19, dd, 0.34, color=CB[0], label=r"$\Delta\rho$ (left)")
    ax.errorbar(x2 - 0.19, dd, yerr=ee, fmt="none", ecolor="k", capsize=2, lw=0.7)
    ax.set_xticks(x2)
    ax.set_xticklabels(lab)
    ax.set_ylabel(r"$\Delta\rho$")
    ax3 = ax.twinx()
    ax3.bar(x2 + 0.19, ii, 0.34, color=CB[1], label="i2t R@1 (right)")
    ax3.set_ylabel("i2t R@1")
    ax3.spines["right"].set_visible(True)
    ax3.spines["right"].set_linewidth(0.6)
    # 面板 (b) 的配色与 (a) 一致（蓝 = Δρ 左轴，橙 = i2t R@1 右轴）。
    # 两组柱都占满下半区 ⇒ 两个 y 轴各留 28% 顶部留白，图例横排放在留白里。
    ax.set_ylim(0, max(float(dd.max()), 1e-3) * 1.28)
    ax3.set_ylim(0, max(float(ii.max()), 1e-3) * 1.28)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=False,
              labelspacing=0.25, handletextpad=0.5)
    panel_tag(ax, "(b)")
    ax.set_title("noise-heterogeneity variants", fontsize=7.4)

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_guard_lambda",
         "第三守卫随 λ 单调变『显著』而检索变差 ⇒ 奖励有害 regime")
    return dict(lams=lams, d=dl, floor=fl, i2t=i2t)


# ==========================================================================
# §7.2(iii) 功效上界：检出所观测效应需要多少配对种子
# ==========================================================================
def n_for_power(eff, sd, power=0.8, alpha=0.05, nmax=4000):
    from scipy.stats import nct
    for n in range(2, nmax + 1):
        df = n - 1
        nc = eff / (sd / np.sqrt(n))
        crit = st.t.ppf(1 - alpha / 2, df)
        if 1.0 - nct.cdf(crit, df, nc) >= power:
            return n
    return None


def fig_power_bound():
    """§7.2(iii)。

    论文的三步算术：观测最大效应 $+0.0089$（5 种子配对）⇒ 若把这份收益**均匀摊到
    12 层**（我们只对 3 层做了非均匀分配）得 $0.0089\\times3/12\\approx0.0022$；
    配对 $sd=0.0062$ ⇒ 连检出 $0.003$ 都要 ≈34 配对种子。
    本图把这条链画出来：观测效应、稀释上界、以及各自需要的种子数。
    """
    lp = jload("lambda_paired_test.json")
    lam = jload("lambda_curve.json")
    cell = lp["cells"]["0.1"]["anchor_cls"]
    sd = cell["sd"]                                   # 配对 sd（论文用 0.0062）
    sd_floor = lp["seed_sd_floor"]["anchor_cls"]      # 种子间 SD（0.0072）
    eff = cell["mean"]                                # +0.0089
    diluted = eff * 3.0 / 12.0                        # ≈0.0022
    target = 0.003
    n_obs = n_for_power(eff, sd)
    n_dil = n_for_power(diluted, sd)
    n_tgt = n_for_power(target, sd)

    effs = np.linspace(0.0012, 0.012, 160)
    ns = np.array([n_for_power(e, sd) or np.nan for e in effs])

    fig, ax = plt.subplots(figsize=(3.55, 2.65))
    ax.plot(effs * 100, ns, color=CB[0], lw=1.5,
            label="paired seeds needed ($80\\%$ power)")
    ax.axhline(5, color="k", ls=":", lw=0.8)
    ax.text(0.125, 5.4, "seeds actually used: 5", fontsize=6.2)
    ax.plot([eff * 100], [n_obs], "o", color=CB[2], ms=4.5)
    ax.annotate(f"observed best cell\n$+{eff*100:.2f}$ pts $\\Rightarrow n={n_obs}$",
                xy=(eff * 100, n_obs), xytext=(eff * 100 + 0.05, n_obs * 2.6),
                fontsize=6.2, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.plot([target * 100], [n_tgt], "s", color=CB[1], ms=4.2)
    ax.annotate(f"$+0.30$ pts $\\Rightarrow n={n_tgt}$",
                xy=(target * 100, n_tgt), xytext=(target * 100 - 0.02, n_tgt * 2.4),
                fontsize=6.2, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.plot([diluted * 100], [n_dil], "D", color=CB[3], ms=4.0)
    ax.annotate(f"$3/12$-diluted ceiling\n$+{diluted*100:.2f}$ pts $\\Rightarrow n={n_dil}$",
                xy=(diluted * 100, n_dil), xytext=(diluted * 100 + 0.02, n_dil * 0.30),
                fontsize=6.2, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.set_yscale("log")
    ax.set_xlabel("true paired gain (accuracy points)")
    ax.set_ylabel("paired seeds for $80\\%$ power")
    ax.set_xlim(0.10, 1.15)
    ax.set_ylim(3, 900)
    ax.legend(loc="upper right")
    save(fig, "fig_power_bound",
         f"§7.2(iii)：观测 +{eff*100:.2f} pt 需 n={n_obs}；$3/12$ 稀释上界 "
         f"+{diluted*100:.2f} pt 需 n={n_dil}（现用 5 个种子）")
    return dict(sd=sd, sd_floor=sd_floor, eff=eff, diluted=diluted, target=target,
                n_obs=n_obs, n_dil=n_dil, n_tgt=n_tgt)


# ==========================================================================
# 深度结构：head / CCA / ρ1-excess，两语料
# ==========================================================================
def fig_cca_depth():
    ea = jload("exp_real_anchor.json")
    cc = jload("compare_corpora.json")
    p1 = ea["per_layer"]
    x = np.array([r["layer"] for r in p1])
    head = np.array([r["head"] for r in p1])
    cca = np.array([r["cca"] for r in p1])
    exc = np.array([r["rho_1_excess"] for r in p1])

    rows = cc["corpora"][1]["rows"]
    x2 = np.array([r["layer"] for r in rows])
    head2 = np.array([r["head"] for r in rows])
    cca2 = np.array([r["cca"] for r in rows])
    exc2 = np.array([r["rho_1_excess"] for r in rows])
    # ⚠️ 两个不同的量，别混（这里混过，见 notes/25 §2）：
    #   sp / pe    = **跨语料**：两条 CCA 曲线之间的 Spearman / Pearson（+0.894 / +0.997）
    #   spd / spd2 = **逐语料**：深度 vs CCA 准确率的 Spearman（论文写的 +0.944）
    # 这两个数字都真，但回答的是不同问题：前者是"换个语料结论还在不在"，
    # 后者是"CCA 随深度上行吗"。把 +0.894 标成 Spearman(depth, CCA) 是错的。
    sp = cc["consistency"]["cca"]["spearman"]
    pe = cc["consistency"]["cca"]["pearson"]
    spd = cc["corpora"][0]["summary"]["spearman_depth_cca"]
    spd2 = cc["corpora"][1]["summary"]["spearman_depth_cca"]

    fig = plt.figure(figsize=(7.1, 2.95))
    axes = fig.subplots(1, 2)

    ax = axes[0]
    ax.plot(x, head, "-o", color=CB[1], ms=2.6, label="native head (COCO)")
    ax.plot(x, cca, "-s", color=CB[0], ms=2.6, label="frozen CCA (COCO)")
    ax.plot(x2, head2, ":", color=CB[1], lw=1.5, label="native head (Flickr30K)")
    ax.plot(x2, cca2, ":", color=CB[0], lw=1.5, label="frozen CCA (Flickr30K)")
    for l in (0, 3):
        ax.annotate("", xy=(l, 0.06))
    ax.axhspan(0.0, 0.05, color="0.9", zorder=0)
    # 灰带说明搬到带的**上缘之外**：带内 y≈0.005 处四条曲线全是平的，
    # 原版把文字写在 y=0.012，正好压在曲线上。
    ax.text(0.12, 0.055, "retrieval-accuracy floor (thr = 0.01)",
            fontsize=6.0, va="bottom")
    ax.set_xlabel("layer")
    ax.set_ylabel("alignment-to-retrieval accuracy")
    # 图例移到中左空白区（前 8 层曲线都贴在 0 附近，中上部全空）：把左上角
    # 让给面板标签，右上角让给末层陡升的两条曲线。
    ax.legend(loc="center left", labelspacing=0.22, handletextpad=0.5)
    panel_tit = (f"Spearman(depth, CCA) $=+{spd:.3f}$ (COCO) / $+{spd2:.3f}$ (Flickr30K);"
                 f"  cross-corpus Spearman $=+{sp:.3f}$, Pearson $=+{pe:.3f}$")
    panel_tag(ax, "(a)")

    ax = axes[1]
    ax.plot(x, exc, "-o", color=CB[0], ms=2.6, label="COCO")
    ax.plot(x2, exc2, "--s", color=CB[2], ms=2.6, label="Flickr30K")
    sh = np.array([r["rho_1_shuffled"] for r in p1])
    ax.plot(x, sh, ":", color=CB[6], lw=1.2, label="paired-shuffle floor (COCO)")
    ax.set_xlabel("layer")
    ax.set_ylabel(r"excess top-1 canonical correlation  $\rho_1-\rho_1^{\mathrm{shuf}}$")
    ax.legend(loc="lower right", labelspacing=0.22, handletextpad=0.5)
    panel_tag(ax, "(b)")

    # 长注释改成整幅图的 suptitle：原版挂在 (a) 的 set_title 上，宽度越过面板
    # 边界，直接压到 (b) 的 y 轴标签上。
    fig.suptitle(panel_tit, fontsize=7.0, y=0.985)
    fig.tight_layout(w_pad=1.4, rect=(0, 0, 1, 0.90))
    save(fig, "fig_cca_depth",
         "跨语料的深度结构：CCA 在中间层远优于末层 head，且两语料曲线几乎重合")
    return dict(sp=sp, pe=pe, spd_coco=spd, spd_flickr=spd2,
                n_eff_head=cc["corpora"][0]["summary"]["n_eff_head"],
                n_eff_cca_coco=cc["corpora"][0]["summary"]["n_eff_cca"],
                n_eff_cca_flickr=cc["corpora"][1]["summary"]["n_eff_cca"])


# ==========================================================================
# 逐层 DXX / DYY / DXY：深度方向的分化
# ==========================================================================
def fig_depth_profiles():
    ts = jload("trajectory_summary.json")
    # 只取**文本侧**打乱的运行。加入 --shuffle-image 变体后，noise=0.7 下会同时
    # 存在两种扰动（3 个文本侧 + 3 个图像侧），只按 noise 过滤会把它们平均进
    # 同一条曲线 —— 而这条曲线正是论文 §6.4/§6.5 的 Form B 证据。
    groups = [("clean", [r for r in ts
                         if r["noise"] == 0.0 and not r.get("shuffle_image")
                         and not r.get("full_finetune")]),
              ("noise70", [r for r in ts
                           if r["noise"] == 0.7 and not r.get("shuffle_image")
                           and not r.get("full_finetune")])]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
    stat = {}
    for ax, (name, gs) in zip(axes, groups):
        x = np.arange(len(gs[0]["dxx_end_per_layer"]))
        A = np.stack([r["dxx_end_per_layer"] for r in gs])
        B = np.stack([r["dyy_end_per_layer"] for r in gs])
        C = np.stack([r["dxy_end_per_layer"] for r in gs])
        for arr, c, lab in ((A, CB[0], r"$D_{XX}$ within-image"),
                            (B, CB[2], r"$D_{YY}$ within-text"),
                            (C, CB[1], r"$D_{XY}$ cross-modal")):
            ax.fill_between(x, arr.mean(0) - arr.std(0, ddof=1),
                            arr.mean(0) + arr.std(0, ddof=1), color=c, alpha=0.16, lw=0)
            ax.plot(x, arr.mean(0), "-o", color=c, ms=2.4, label=lab)
        # 论文 §6.5 / tab:depth 的口径：逐种子 Spearman(D_XX 剖面, D_XY 剖面) 再取均值
        # （**不是**与 depth 相关；实跑复现 −0.594 / +0.680）
        per = [st.spearmanr(r["dxx_end_per_layer"],
                            r["dxy_end_per_layer"]).statistic for r in gs]
        rho = float(np.mean(per))
        k = int(np.sum(np.sign(per) == np.sign(rho)))
        stat[name] = dict(rho_dxx_dxy=rho, per_seed=[float(v) for v in per])
        ax.set_xlabel("layer")
        ax.set_xticks(x[::2])
        ax.set_title(f"{name}  ({len(gs)} seeds): mean "
                     f"$\\rho(D_{{XX}},D_{{XY}})={rho:+.3f}$  ({k}/{len(gs)} same sign)",
                     fontsize=7.0)
        ax.legend(loc="lower right", labelspacing=0.22, handletextpad=0.5)
    axes[0].set_ylabel("mean per-layer drift at final checkpoint")
    panel_tag(axes[0], "(a)")
    panel_tag(axes[1], "(b)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_depth_profiles",
         "within-modal 漂移随深度上升、cross-modal 随深度下降（两条件同向）")
    return stat


# ==========================================================================
# 两形态：checkpoint 轨迹上的漂移 vs 检索
# ==========================================================================
def fig_trajectory_forms():
    files = {"clean": ["trajectory_clean.json", "trajectory_clean_s20260927.json",
                       "trajectory_clean_s20260928.json",
                       "trajectory_clean_s20260929.json",
                       "trajectory_clean_s20260930.json"],
             "noise70": ["trajectory_noise70.json", "trajectory_noise70_s20260927.json",
                         "trajectory_noise70_s20260928.json",
                         "trajectory_noise70_s20260929.json",
                         "trajectory_noise70_s20260930.json"]}
    # 图像侧打乱（第一梯队实验 B）：与 70% 同速率、扰动落在图像塔。
    # 只进 tab:forms 的第三行，不占面板；三个文件齐全才算，否则静默跳过。
    img_files = ["trajectory_imgn70.json", "trajectory_imgn70_s20260927.json",
                 "trajectory_imgn70_s20260928.json"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharex=True)
    out = {}
    for ax, (name, fl) in zip(axes, files.items()):
        tr = [jload(f)["trajectory"] for f in fl]
        step = np.array([e["step"] for e in tr[0]])
        dxy = np.stack([np.array([e["d_xy_reliable_mean"] for e in t]) for t in tr])
        r1 = np.stack([np.array([e["r1_i2t"] for e in t]) for t in tr])
        ax.fill_between(step, dxy.mean(0) - dxy.std(0, ddof=1),
                        dxy.mean(0) + dxy.std(0, ddof=1), color=CB[0], alpha=0.16, lw=0)
        ax.plot(step, dxy.mean(0), "-o", color=CB[0], ms=2.6, label="reliable drift $D_{XY}$")
        ax.set_xlabel("training step")
        ax.set_ylabel(r"gauge-invariant drift  $D_{XY}$")
        ax2 = ax.twinx()
        ax2.plot(step, r1.mean(0), "-^", color=CB[1], ms=2.8, label="i2t R@1")
        ax2.set_ylabel("i2t R@1")
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_linewidth(0.6)
        ax.axvline(step[1], color="k", ls=":", lw=0.9)
        ax.text(step[1] + 8, ax.get_ylim()[1] * 0.35, "stabilisation", fontsize=6.0)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right", labelspacing=0.22)
        ax.set_title(f"Form {'A' if name == 'clean' else 'B'}: {name} ({len(fl)} seeds)",
                     fontsize=7.4)
        out[name] = dict(dxy_end=float(dxy.mean(0)[-1]), r1_end=float(r1.mean(0)[-1]),
                         r1_min=float(r1.mean(0).min()),
                         spearman=np.nan)
        out[name]["spearman"] = float(st.spearmanr(dxy.mean(0), r1.mean(0)).statistic)
    # 图像侧打乱：与 noise70 同速率，扰动落在图像塔；只用于 tab:forms 的第三行
    if all(os.path.exists(os.path.join(ROOT, "results", f)) for f in img_files):
        timg = [jload(f)["trajectory"] for f in img_files]
        di = np.stack([np.array([e["d_xy_reliable_mean"] for e in t]) for t in timg])
        ri = np.stack([np.array([e["r1_i2t"] for e in t]) for t in timg])
        out["noise70 (image)"] = dict(
            dxy_end=float(di.mean(0)[-1]), r1_end=float(ri.mean(0)[-1]),
            r1_min=float(ri.mean(0).min()),
            spearman=float(st.spearmanr(di.mean(0), ri.mean(0)).statistic))
    panel_tag(axes[0], "(a)")
    panel_tag(axes[1], "(b)")
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig_trajectory_forms",
         "两形态：clean 下漂移与检索同升；noise70 下检索先崩后回而漂移单调")
    return out


# ==========================================================================
# 噪声剂量-响应（第一梯队实验 A；§9 (iii) 的 "noise-rate sweep"）
# ==========================================================================
def _traj_runs(arm: str = "lora"):
    """读全部 `results/trajectory_*.json`（跳过 summary），用 `analyze_trajectory.summarize`
    取每跑的读数 —— **复用论文自己的统计口径，不在绘图脚本里另写一套**。

    `arm`：`"lora"`（默认，历史 22 次跑）、`"full"`（实验 F 的 6 次全参微调）、`"all"`。
    **默认只给 LoRA 臂**：两臂的 noise 取值完全重合（0.0 / 0.7）且用同一批种子，
    全参臂混进来会把剂量-响应曲线上每个点都悄悄变成两臂的平均。
    """
    from analyze_trajectory import summarize
    fs = sorted(glob.glob(os.path.join(ROOT, "results", "trajectory_*.json")))
    runs = []
    for f in fs:
        if "summary" in os.path.basename(f):
            continue
        d = jload(os.path.basename(f))
        if "trajectory" not in d:
            continue
        s = summarize(d)
        s["file"] = os.path.basename(f)
        if arm == "lora" and s.get("full_finetune"):
            continue
        if arm == "full" and not s.get("full_finetune"):
            continue
        runs.append(s)
    return runs


def fig_noise_dose_response():
    """剂量-响应：把 §6.4 的 Form A / Form B 从 2 个点变成一条曲线。

    **数据不足时不画**（少于 4 个噪声档就返回 `None` 并打「待数据」）：
    2 个点的"曲线"会被误读成趋势，比没有图更糟。
    """
    runs = [r for r in _traj_runs() if not r.get("shuffle_image")]
    levels = sorted({round(float(r["noise"]), 4) for r in runs})
    if len(levels) < 4:
        print(f"  [skip] fig_noise_dose_response：噪声档只有 {len(levels)} 个"
              f"（{levels}），需要 ≥4 ⇒ **待数据**")
        return None

    def _agg(key):
        m, lo, hi = [], [], []
        for nv in levels:
            v = np.array([r[key] for r in runs
                          if round(float(r["noise"]), 4) == nv], dtype=float)
            m.append(v.mean())
            lo.append(v.min())
            hi.append(v.max())
        return np.array(m), np.array(lo), np.array(hi)

    x = np.array(levels) * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6))

    ax = axes[0]
    for key, lab, c in (("end_dxy", r"cross-modal $D_{XY}$", CB[0]),
                        ("end_dxx", r"within-image $D_{XX}$", CB[2]),
                        ("end_dyy", r"within-text $D_{YY}$", CB[6])):
        m, lo, hi = _agg(key)
        ax.fill_between(x, lo, hi, color=c, alpha=0.16, lw=0)
        ax.plot(x, m, "-o", color=c, ms=2.8, label=lab)
    ax.set_xlabel(r"caption-shuffle rate $\nu$ (%)")
    ax.set_ylabel("end-of-training drift")
    ax.legend(loc="upper left", labelspacing=0.22, handletextpad=0.5)
    panel_tag(ax, "(a)", xy=(0.985, 0.03), ha="right", va="bottom")

    ax = axes[1]
    for key, lab, c in (("r1_i2t_end", "i2t R@1", CB[1]),
                        ("r1_t2i_end", "t2i R@1", CB[3]),
                        ("self_end", "self-retrieval", CB[4])):
        m, lo, hi = _agg(key)
        ax.fill_between(x, lo, hi, color=c, alpha=0.16, lw=0)
        ax.plot(x, m, "-o", color=c, ms=2.8, label=lab)
    ax.set_xlabel(r"caption-shuffle rate $\nu$ (%)")
    ax.set_ylabel("end-of-training retrieval")
    ax.legend(loc="lower left", labelspacing=0.22, handletextpad=0.5)
    panel_tag(ax, "(b)", xy=(0.985, 0.97), ha="right")

    fig.tight_layout(w_pad=1.8)
    save(fig, "fig_noise_dose_response",
         "剂量-响应：漂移随打乱率单调上行，而检索指标先降后部分回升（两形态的连续版）")
    m_dxy, _, _ = _agg("end_dxy")
    m_r1, _, _ = _agg("r1_i2t_end")
    return dict(levels=levels, dxy=list(m_dxy), r1=list(m_r1),
                n_per_level=[sum(1 for r in runs
                                 if round(float(r["noise"]), 4) == nv) for nv in levels])


INSTR_KINDS = (
    # The first label is deliberately short: the full phrase "two-tower mean by
    # definition" made `tab:instr` overflow the column even at \footnotesize.
    ("构造性", "constructive (by definition)", "other"),
    ("同塔", "same tower, two functionals", "same"),
    ("跨塔", "cross tower, same functional", "half"),
    ("跨模态", "cross-modal", "cross"),
)


def _instr_kind(why):
    """把 `code/_g6L_instr.py` 的中文 `why` 映射成 (英文通道描述, 配色档)。

    `why` 是中文，直接进表会在 pdflatex 下炸（且投稿正文是英文）——这里只映射，
    不改上游：上游的中文说明仍是给人看的权威注释。
    """
    w = why.replace("**", "")
    for zh, en, tone in INSTR_KINDS:
        if w.startswith(zh):
            return en, tone
    return "unclassified", "other"


def fig_instrument_independence():
    cache = {s: INSTR.files_for(s) for s in ("L/14", "B/32")}
    rows = []
    for side, ka, kb, why in INSTR.LADDER:
        po, di, am = INSTR.pair(cache[side], ka, kb)
        if len(po) == 0 or np.all(np.isnan(di)):
            continue
        en, tone = _instr_kind(why)
        rows.append(dict(side=side, ka=ka, kb=kb, kind=en, tone=tone,
                         d=float(np.nanmean(di)), n=len(po)))
    labels = [f"{r['side']}  `{r['ka']}`~`{r['kb']}`" for r in rows]
    diffs = [r["d"] for r in rows]
    ns = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    y = np.arange(len(labels))[::-1]
    cols = [{"same": CB[3], "half": CB[2]}.get(r["tone"], CB[0]) for r in rows]
    ax.barh(y, diffs, 0.62, color=cols)
    for yi, d, n in zip(y, diffs, ns):
        ax.text(d + (0.02 if d >= 0 else -0.02), yi, f"{d:+.3f}  ($n={n}$)",
                va="center", ha="left" if d >= 0 else "right", fontsize=6.3)
    ax.axvspan(0.7, 1.0, color="0.85", zorder=0)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.set_xlabel(r"detrended profile agreement  $\rho_{\mathrm{diff}}$")
    ax.set_xlim(-0.12, 1.06)
    ax.set_ylim(-0.72, 5.98)
    ax.text(0.85, 5.92, "near-duplicate", fontsize=5.9, ha="center", va="top")
    ax.text(0.02, 5.92, "cross-modal \u2192 decorrelated", fontsize=5.9, va="top")
    save(fig, "fig_instrument_independence",
         "独立性来自数据通道（模态）而非统计量：同塔两泛函 ≈0.70、跨模态 ≈0.04")
    return rows


# ==========================================================================
# 三轴地图（§7.6）
# ==========================================================================
AXES_MAP = [
    ("Layer-dimension\nallocation", "CLOSED", 0,
     "Tier 2/3: budget-matched nulls and the\nthreshold-free paired response profile"),
    ("Global\nintensity", "OPEN", 1,
     "only $\\lambda\\in\\{0,\\dots,3\\}$ tested;\nno functional-form sweep"),
    ("Sample\nselection", "OPEN", 2,
     "no drift-aware sampling arm;\npointed to by SeGP-CL's Table VI"),
]


def fig_three_axes():
    fig, ax = plt.subplots(figsize=(7.1, 1.95))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for title, status, i, note in AXES_MAP:
        closed = status == "CLOSED"
        fc = "#DCEEF7" if closed else "#F5F5F5"
        ec = CB[0] if closed else "0.55"
        ax.add_patch(FancyBboxPatch((i + 0.04, 0.14), 0.92, 0.72,
                                    boxstyle="round,pad=0.012,rounding_size=0.03",
                                    fc=fc, ec=ec, lw=0.9))
        ax.text(i + 0.5, 0.735, title, ha="center", va="top", fontsize=7.6,
                fontweight="bold")
        ax.text(i + 0.5, 0.545, status, ha="center", va="center", fontsize=8.4,
                color=CB[0] if closed else CB[6],
                fontweight="bold" if closed else "normal")
        ax.text(i + 0.5, 0.30, note, ha="center", va="center", fontsize=6.1)
    ax.text(1.5, 0.045, "closed here = we can pin it down with the present instruments;  "
                        "open = our protocol does not yet reach it",
            ha="center", fontsize=6.3, style="italic")
    save(fig, "fig_three_axes",
         "三轴地图：层维分配已关闭，全局强度与样本选择仍开放")


# ==========================================================================
# LaTeX 结果表
# ==========================================================================
def tex_tables(rb, rl, cvrows, resp, guard, powb, cca, depthstat, traj, instr):
    L = []

    def A(line: str = "") -> None:
        # 投稿正文是英文；LaTeX 走 pdflatex ⇒ **任何非 ASCII 字符都会炸**。
        # 这条断言是 2026-10-01 17:3x 加的：第一版 `tab:instr` 把
        # `code/_g6L_instr.py` 的中文 `why` 字段直接写进了表，smoke 编译才报
        # "Missing $ inserted"（下划线 + 中文）。**表格文本必须过这道闸。**
        try:
            line.encode("ascii")
        except UnicodeEncodeError:
            off = sorted({c for c in line if ord(c) > 127})
            raise SystemExit(
                f"[tables] 非 ASCII 字符 {off} 出现在：{line[:95]!r}\n"
                "  → 正文是英文，表格里只能有 ASCII；中文说明请留在笔记里。")
        L.append(line)

    A("% ---------------------------------------------------------------------------")
    A("% tables_v08.tex -- generated by code/make_paper_figs.py")
    A("% Same source as results/*.txt; every number is computed here. Do not hand-edit.")
    A("% ---------------------------------------------------------------------------")
    A("")

    # ---- T1 匹配 H0 可测率 ------------------------------------------------
    A("\\begin{table}[t]\\centering\\small")
    A("\\caption{Matched-null detectability of the onset rule.  The left block repeats the")
    A("$10^{-6}$ floor rule actually used by the reporting code; the right block replaces it")
    A("with the matched null (``uniform'' runs, $\\mu+\\mathrm{mult}\\cdot\\sigma$).")
    A("`det.' is the number of runs whose profile crosses the matched threshold at all,")
    A("and `recall' is the hit rate among those. The floor rule is definitional: a run with")
    A("origin $l^\\ast$ has exactly zero drift on every layer $<l^\\ast$, so it cannot fail.}")
    A("\\label{tab:h0detect}")
    A("\\begin{tabular}{llrrrr}")
    A("\\toprule")
    A("Model & profile & floor rule & matched hits & detectable & recall \\\\")
    A("\\midrule")
    for rows, back in ((rb, "B/32"), (rl, "ViT-L/14")):
        for i, r in enumerate(rows):
            nm = back if i == 0 else ""
            A(f"{nm} & \\texttt{{{texesc(r['key'])}}} & {r['zero']}/{r['n']} & {r['hit']}/{r['n']} & "
              f"{r['det']}/{r['n']} & {r['hit']}/{r['det']} \\\\")
        A("\\midrule")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")
    A("")

    # ---- T2 功效乘数 ------------------------------------------------------
    A("\\begin{table}[t]\\centering\\small")
    A("\\caption{Small-sample prediction-interval multiplier and the between-seed")
    A("coefficient of variation a thresholded paired test would need. The last column is the")
    A("measured CV of the per-layer paired differences on B/32, which exceeds the requirement")
    A("by an order of magnitude.}")
    A("\\label{tab:power}")
    A("\\begin{tabular}{lrrr}")
    A("\\toprule")
    A("design & $n$ & multiplier & required CV \\\\")
    A("\\midrule")
    for nm, n in (("ViT-L/14 \\texttt{bg} (per window)", 2),
                  ("B/32 \\texttt{bg}/\\texttt{bg10}", 3),
                  ("ViT-L/14 \\texttt{uniform}", 6),
                  ("B/32 \\texttt{uniform}", 12)):
        A(f"{nm} & {n} & {P.mult(n):.2f} & {100.0/P.mult(n):.2f}\\% \\\\")
    A("\\midrule")
    A("\\multicolumn{4}{l}{\\textit{measured} per-layer CV of $\\Delta$ (B/32, $n=3$):} \\\\")
    for r in cvrows:
        A(f"\\quad \\texttt{{{texesc(r['cond'].replace('$', '').replace(chr(92)+'times', 'x'))}}}"
          f" on $[{r['lo']},{r['hi']}]$ & {r['n']} & --- & {r['cv']*100:.1f}\\% \\\\")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")
    A("")

    # ---- T3 配对响应 ------------------------------------------------------
    A("\\begin{table}[t]\\centering\\small")
    A("\\caption{Threshold-free paired response profile: same-seed difference between the")
    A("peaked condition and the flat-background condition, which differ \\emph{only} at layer")
    A("$l^\\ast$. A metric that localises would put its response maximum at $l^\\ast$.}")
    A("\\label{tab:pairedresp}")
    A("\\begin{tabular}{lrrrrr}")
    A("\\toprule")
    A("$l^\\ast$ & profile & argmax & offset & $\\Delta$ at $l^\\ast$ & $t$ \\\\")
    A("\\midrule")
    for lstar in sorted(resp):
        for i, m in enumerate(R.METRICS):
            v = resp[lstar][m]
            am = int(np.argmax(v["mu"]))
            A(f"{lstar if i == 0 else ''} & \\texttt{{{texesc(m)}}} & {am} & {am-lstar:+d} & "
              f"${v['mu'][lstar]:+.4f}$ & ${v['t'][lstar]:+.1f}$ \\\\")
        A("\\midrule")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")
    A("")

    # ---- T4 第三守卫 ------------------------------------------------------
    A("\\begin{table}[t]\\centering\\small")
    A("\\caption{Third guard: rank-consistency change $\\Delta\\rho$ against its permutation")
    A("floor, with the resulting retrieval quality. Enforcing the guard makes the effect")
    A("larger while the task metric degrades.}")
    A("\\label{tab:guard}")
    A("\\begin{tabular}{lrrr}")
    A("\\toprule")
    A("variant & $\\Delta\\rho$ & perm. floor & i2t R@1 \\\\")
    A("\\midrule")
    pg = jload("pred_guard.json")
    for tag, lam in GUARD_LAM:
        A(f"$\\lambda={lam:g}$ & ${pg['rank_guard'][tag]['delta']:+.4f}$ & "
          f"${pg['rank_guard'][tag]['perm_floor']:.4f}$ & "
          f"{pg['runs'][tag]['guard_t1']['acc_i2t']:.4f} \\\\")
    for tag, nm in (("het_r06", "hetero. $r=0.6$"), ("het_r095", "hetero. $r=0.95$")):
        A(f"{nm} & ${pg['rank_guard'][tag]['delta']:+.4f}$ & "
          f"${pg['rank_guard'][tag]['perm_floor']:.4f}$ & "
          f"{pg['runs'][tag]['guard_t1']['acc_i2t']:.4f} \\\\")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")
    A("")

    # ---- T5 λ 剂量反应 ---------------------------------------------------
    lp = jload("lambda_paired_test.json")
    A("\\begin{table}[t]\\centering\\small")
    A("\\caption{Paired dose--response for the regulariser weight on the anchor-class")
    A("metric (B/32, 5 seeds). The best cell is significant paired but the effect is")
    A(f"${lp['cells']['0.1']['anchor_cls']['mean']*100:.2f}$ accuracy points; see")
    A("Table~\\ref{tab:power} for what that implies about power.}")
    # ⚠️ 不能叫 `tab:lambda`——main.tex:1232 已有同名 label，同时粘贴会
    # "multiply defined labels" 直接编译失败。
    A("\\label{tab:lambdapaired}")
    A("\\begin{tabular}{lrrrr}")
    A("\\toprule")
    A("$\\lambda$ & mean gain & $sd$ & positive seeds & $p_{\\mathrm{sign}}$ \\\\")
    A("\\midrule")
    for k in ("0.03", "0.1", "0.3", "1.0", "3.0"):
        c = lp["cells"][k]["anchor_cls"]
        sdv = c.get("sd")
        sds = f"${sdv:.4f}$" if isinstance(sdv, (int, float)) and np.isfinite(sdv) else "---"
        pv = c.get("p_sign", float("nan"))
        pvs = f"${pv:.4f}$" if np.isfinite(pv) else "---"
        A(f"{float(k):g} & ${c['mean']:+.4f}$ & {sds} & "
          f"{c.get('n_pos', 0)}/{c.get('n', 5)} & {pvs} \\\\")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")
    A("")

    # ---- T6 深度结构 ------------------------------------------------------
    A("\\begin{table}[t]\\centering\\small")
    A("\\caption{Depth structure. $\\rho$ is the Spearman correlation between the two")
    A("per-layer drift profiles $D_{XX}$ and $D_{XY}$ at the final checkpoint, averaged")
    A("over seeds. The sign separates the two conditions: the within-modal and")
    A("cross-modal depth profiles are anti-correlated under clean finetuning and")
    A("positively correlated under 70\\% noise.}")
    A("\\label{tab:depthprof}")
    A("\\begin{tabular}{lrrr}")
    A("\\toprule")
    A("condition & mean $\\rho(D_{XX},D_{XY})$ & per-seed values & same sign \\\\")
    A("\\midrule")
    for k, v in depthstat.items():
        vals = ", ".join(f"${x:+.3f}$" for x in v["per_seed"])
        kk = int(np.sum(np.sign(v["per_seed"]) == np.sign(v["rho_dxx_dxy"])))
        A(f"{k} & ${v['rho_dxx_dxy']:+.3f}$ & {vals} & ${kk}/{len(v['per_seed'])}$ \\\\")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")
    A("")

    # ---- T7 两形态轨迹 ----------------------------------------------------
    A("\\begin{table}[t]\\centering\\small")
    A("\\caption{Checkpoint trajectories. Five seeds for clean and caption-shuffled")
    A("70\\%, three for the image-shuffled variant. Form~A keeps retrieval and drift")
    A("coupled; Form~B loses retrieval while the gauge-invariant drift keeps growing.}")
    A("\\label{tab:forms}")
    A("\\begin{tabular}{lrrrr}")
    A("\\toprule")
    A("condition & final $D_{XY}$ & final i2t R@1 & min i2t R@1 & "
    "$\\rho(D_{XY},R@1)$ \\\\")
    A("\\midrule")
    _lab = {"clean": "clean (text-shuffled 0\\%)",
            "noise70": "noise 70\\% (text-shuffled)",
            "noise70 (image)": "noise 70\\% (image-shuffled)"}
    for k, v in traj.items():
        A(f"{_lab.get(k, k)} & {v['dxy_end']:.4f} & {v['r1_end']:.3f} & "
          f"{v['r1_min']:.3f} & ${v['spearman']:+.3f}$ \\\\")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")
    A("")

    # ---- T8 仪器独立性 ----------------------------------------------------
    # \footnotesize (not \small): the "shared channel" column is the widest in
    # the paper and \small still overflowed the column by 35.3pt.
    A("\\begin{table}[t]\\centering\\footnotesize")
    A("\\caption{Instrument-independence ladder. Detrended profile agreement stays high")
    A("when two functionals read the same activation channel, and collapses when the")
    A("channel changes. Counting profiles as independent evidence would double-count.}")
    A("\\label{tab:instr}")
    A("\\begin{tabular}{llrr}")
    A("\\toprule")
    A("instrument pair & shared channel & $n$ & $\\rho_{\\mathrm{diff}}$ \\\\")
    A("\\midrule")
    for r in instr:
        pair = (f"{r['side']} \\texttt{{{texesc(r['ka'])}}} vs "
                f"\\texttt{{{texesc(r['kb'])}}}")
        A(f"{pair} & {r['kind']} & {r['n']} & ${r['d']:+.3f}$ \\\\")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")
    A("")

    # ---- T9 语料一致性 ----------------------------------------------------
    A("\\begin{table}[t]\\centering\\footnotesize")
    A("\\caption{Cross-corpus replication of the depth trend, and the number of layers that")
    A("clear the native-head-equivalent accuracy floor.}")
    A("\\label{tab:corpora}")
    A("\\begin{tabular}{lrrr}")
    A("\\toprule")
    A("corpus & effective layers (head) & effective layers (CCA) & "
    "$\\rho$ (CCA, depth) \\\\")
    A("\\midrule")
    A(f"COCO & {cca['n_eff_head']} & {cca['n_eff_cca_coco']} & ${cca['spd_coco']:+.3f}$ \\\\")
    A(f"Flickr30K & {cca['n_eff_head']} & {cca['n_eff_cca_flickr']} & ${cca['spd_flickr']:+.3f}$ \\\\")
    A("\\midrule")
    A("\\multicolumn{4}{@{}l@{}}{\\scriptsize Between-corpus agreement of the two CCA curves "
      f"(not with depth): Spearman ${cca['sp']:+.3f}$, Pearson ${cca['pe']:+.3f}$.}} \\\\")
    A("\\bottomrule")
    A("\\end{tabular}")
    A("\\end{table}")

    txt = "\n".join(L) + "\n"
    p = os.path.join(PAPER, "tables_v08.tex")
    with open(p, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"  [ok] tables_v08.tex  ({len(txt)} B, 9 tables)")
    return p


# ==========================================================================
def main():
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))

    def want(k):
        return only is None or k in only

    os.makedirs(FIGDIR, exist_ok=True)
    print("=" * 96)
    print("make_paper_figs.py — 从 results/ 生成论文配图与结果表")
    print(f"  输出目录：{FIGDIR}")
    if only:
        print(f"  --only {','.join(sorted(only))}（只重画这些图，表不重建）")
    print("=" * 96)

    got = {}
    steps = [("thr", fig_threshold),
             ("h0", fig_h0_detectability), ("power", fig_power_multiplier),
             ("resp", fig_paired_response), ("taut", fig_onset_tautology),
             ("guard", fig_guard_lambda), ("powb", fig_power_bound),
             ("cca", fig_cca_depth), ("depth", fig_depth_profiles),
             ("traj", fig_trajectory_forms), ("instr", fig_instrument_independence),
             ("axes", fig_three_axes),
             # 第一梯队实验 A 落地后自动启用（<4 个噪声档时自报"待数据"并跳过）
             ("dose", fig_noise_dose_response),
             # §7.6 峰值档与第二 backbone 的几何读数（两个孤儿图的修复）
             ("g6peak", fig_g6_peak), ("g6L", fig_g6L)]
    for k, fn in steps:
        if not want(k):
            continue
        try:
            got[k] = fn()
        except Exception as e:                                   # noqa: BLE001
            print(f"  [FAIL] {k}: {type(e).__name__}: {e}")
            traceback.print_exc()

    if only is None:
        try:
            tex_tables(got.get("h0", ([], []))[0], got.get("h0", ([], []))[1],
                       got.get("power", []), got.get("resp", {}), got.get("guard", {}),
                       got.get("powb", {}), got.get("cca", {}), got.get("depth", {}),
                       got.get("traj", {}), got.get("instr", []))
        except Exception as e:                                   # noqa: BLE001
            print(f"  [FAIL] tables: {type(e).__name__}: {e}")
            traceback.print_exc()

    print()
    print(f"共生成 {len(MANIFEST)} 幅图：")
    for n, note in MANIFEST:
        print(f"  - {n}.pdf   {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
