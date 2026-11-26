"""
flat_bg_report.py
=================
§7.6「匹配背景参照」的判定脚本。判据见 `notes/18_G6真实模型定位命中率.md` §7.6,
**写定于运行之前**。本脚本只做三件事:

1. 用**与 `uniform` 完全相同的估计量**在 `flat_bg` 上算阈值
   (复用 `g6_report.thr_from`,不另起口径);
2. 对每个 peak 运行算 `onset_flat`,按预注册判据给出 (a)/(b)/不判定;
3. Stage 0: 若阈值被 sd 项主导以致无法越过,用观测到的 mean/sd
   **反解所需最小 n**,先报数再决定是否扩种子(不改判据)。

用法: python -W ignore code/flat_bg_report.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g6_report as R  # noqa: E402

TAIL = R.TAIL
REF = "flat_bg"
TARGET = "peak"
LSTAR = 4          # 预注册判据只针对 l*=4
N_MIN_SEEDS = 3


def thr_at_n(mean, sd, n):
    """阈值 = mean + t(1-p, n-1)*sqrt(1+1/n)*sd(该 n 的乘子)。"""
    from scipy.stats import t as tdist
    mult = float(tdist.ppf(1 - TAIL, n - 1) * np.sqrt(1 + 1 / n))
    return mean + mult * sd, mult


def min_n_for(mean, sd, lstar, target, nmax=80):
    """使**目标层** thr[lstar] < target 的最小 n。

    只约束 l* 那一层的阈值:onset = l* 的**必要条件**是 profile[l*] > thr[l*],
    早层是否也越过需另外单独检查(见 main 里的早层检查)。
    """
    for n in range(3, nmax + 1):
        thr, _ = thr_at_n(mean, sd, n)
        if thr[lstar] < target:
            return n
    return None


def paired_response(runs, ref_cond=REF, tgt_cond=TARGET):
    """**阈值无关**的判别仪器:同种子配对 diff = peak − flat_bg。

    为什么它比 onset-vs-阈值更值钱
    ------------------------------
    peak(l*) 与 flat_bg 的**唯一差别**是第 l* 层的增强(x9 vs x0.273),
    其余 11 层的增强**逐字相同**。所以同种子配对差
    `profile(peak@l*) − profile(flat_bg)` **就是"对第 l* 层单独加预算"的响应剖面**,
    不需要任何 H0 阈值、不受参照强度与 n 的影响。
    ⇒ 若某度量"对单层集中敏感",其响应剖面的 **argmax 应落在 l***;
      若 argmax 系统性下移,则该度量读的是**累积效应**而非局部效应。
    """
    from scipy.stats import t as tdist
    ref = {d["seed"]: d for d in runs if d["condition"] == ref_cond}
    out = {}
    for lstar in sorted({int(d["truth_range"][0]) for d in runs
                         if d["condition"] == tgt_cond}):
        pk = sorted([d for d in runs if d["condition"] == tgt_cond
                     and d["truth_range"] == [lstar, lstar]],
                    key=lambda x: x["seed"])
        print(f"\n[配对响应] peak(l*={lstar}) − {ref_cond}"
              f"　唯一差别 = 第 {lstar} 层增强 ×9 vs ×0.273　{len(pk)} 种子")
        out[lstar] = {}
        for m in R.METRICS:
            D = np.array([R.prof(d, m) - R.prof(ref[d["seed"]], m) for d in pk])
            mu = D.mean(0)
            se = D.std(0, ddof=1) / np.sqrt(len(D))
            tv = mu / se
            am = int(np.argmax(mu))
            # npos/n 只是把上面已经打印过的「l* 处 >0 于 k/n 种子」一并返回，
            # 供绘图脚本复用；不改任何判据、不改任何打印内容。
            out[lstar][m] = dict(mu=mu, t=tv, argmax=am,
                                 npos=int((D[:, lstar] > 0).sum()), n=len(D))
            print(f"  [{m}] argmax 层 = {am}（真值 {lstar}，偏 {am - lstar:+d}）")
            print(f"       diff@l* = {mu[lstar]:+.4f} (t={tv[lstar]:+.2f})"
                  f"；diff@argmax = {mu[am]:+.4f} (t={tv[am]:+.2f})"
                  f"；l* 处 >0 于 {int((D[:, lstar] > 0).sum())}/{len(D)} 种子")
            print("       " + " ".join(f"{v:+.4f}" for v in mu))
    return out


def main():
    runs = R.load()
    ref = [d for d in runs if d["condition"] == REF]
    pk = [d for d in runs if d["condition"] == TARGET]
    print("=" * 100)
    print(f"§7.6 匹配背景参照判定　参照 {REF} n={len(ref)}　peak n={len(pk)}")
    print("=" * 100)
    if len(ref) < N_MIN_SEEDS:
        print(f"参照不足({len(ref)} < {N_MIN_SEEDS}) ⇒ 不判定")
        return
    if not pk:
        print("没有 peak 运行 ⇒ 不判定")
        return

    # ---- 参照自身的阈值剖面 ----
    thr, mult, n = R.thr_from(runs, REF)
    print(f"\n[{REF}] 参照 n={n}，乘子 {mult:.2f}"
          f"（`uniform` n=12 时为 4.01，比值 {mult/4.01:.2f}×）")
    mu = {m: np.array([R.prof(d, m) for d in ref]).mean(0) for m in R.METRICS}
    sd = {m: np.array([R.prof(d, m) for d in ref]).std(0, ddof=1)
          for m in R.METRICS}
    for m in R.METRICS:
        print(f"  [{m}] mean " + " ".join(f"{v:.4f}" for v in mu[m]))
        print(f"  [{m}] sd   " + " ".join(f"{v:.4f}" for v in sd[m]))
        print(f"  [{m}] thr  " + " ".join(f"{v:.4f}" for v in thr[m]))

    # ---- 各 peak 运行的 onset_flat ----
    by_target = {}
    for d in pk:
        by_target.setdefault(int(d["truth_range"][0]), []).append(d)
    res = {}
    for lstar in sorted(by_target):
        ds = sorted(by_target[lstar], key=lambda x: x["seed"])
        print(f"\n目标层 l*={lstar}　{len(ds)} 个种子")
        res[lstar] = {}
        for m in R.METRICS:
            ons = [R.first_over(R.prof(d, m), thr[m]) for d in ds]
            prof_mean = np.array([R.prof(d, m) for d in ds]).mean(0)
            pv4 = float(prof_mean[lstar])
            hits = sum(1 for o, d in zip(ons, ds)
                       if o == d["truth_range"][0])
            res[lstar][m] = (ons, hits, len(ds), pv4, prof_mean)
            print(f"  [{m}] onset_flat {ons}　精确 {hits}/{len(ds)}"
                  f"　剖面@l* {pv4:.4f}　阈值@l* {thr[m][lstar]:.4f}"
                  f"　余量 {pv4/thr[m][lstar]:.2f}×")

    # ---- 预注册判定(只针对 l*=4 的 cka) ----
    ons, hits, tot, pv, _pm = res[LSTAR]["cka"]
    print(f"\n{'-' * 100}\n预注册判定(§7.6,l*={LSTAR},cka)\n{'-' * 100}")
    need = 2 * tot / 3
    if hits >= need:
        print(f"  ⇒ **(a) 参照假象成立**:cka onset_flat = {LSTAR} 于 {hits}/{tot} 种子"
              f"(≥2/3)")
        print("     ⇒ G6 的 cka 结论改写为**参照依赖**;")
        print("       `uniform` 参照下的 0/3 记为**假阴性**。")
    elif (tot - hits) >= need:
        print(f"  ⇒ **(b) 度量性质成立**:cka onset_flat ≠ {LSTAR} 于"
              f" {tot - hits}/{tot} 种子(≥2/3)")
        print("     ⇒ cka 对单层集中确实不敏感,与参照无关,结论更强。")
    else:
        print(f"  ⇒ **不判定**(命中 {hits}/{tot},未达任一 2/3 门槛)⇒ 只报原始值。")

    # ---- 辅助读数:cca ----
    ons_c, hits_c, tot_c, pv_c, _pmc = res[LSTAR]["cca"]
    print(f"\n辅助读数(同向性检查):cca onset_flat {ons_c} ⇒ 精确 {hits_c}/{tot_c}")
    if hits_c >= need:
        print("  ⇒ 两条剖面**同向生效**,参照替换方向一致。")
    elif any(o is not None and o < LSTAR for o in ons_c):
        print("  ⇒ ⚠️ cca 提前(<l*)⇒ 阈值被压得过低、背景未抵消干净"
              "⇒ **§7.6 读数作废**(预注册已写明)。")
    else:
        print("  ⇒ cca 未回到 l*,但与 cka 方向一致 ⇒ 报原始值。")

    # ---- Stage 0:所需最小 n ----
    print(f"\n{'-' * 100}\nStage 0(先算功效,不靠运气)\n{'-' * 100}")
    for m in R.METRICS:
        ons_m, hits_m, tot_m, pv_m, _pm_ = res[LSTAR][m]
        if hits_m >= need:
            print(f"  [{m}] 已达判据,n={tot_m} 足够。")
            continue
        mn = min_n_for(mu[m], sd[m], LSTAR, pv_m)
        print(f"  [{m}] 未达判据。用观测 mean/sd 反解:使 thr(l*={LSTAR}) < 剖面@l*"
              f"({pv_m:.4f}) 需 **n ≥ {mn}**"
              f"（当前 n={tot_m},乘子 {mult:.2f}）")
        for nn in (3, 6, 12, 24, 36):
            t_, mm_ = thr_at_n(mu[m], sd[m], nn)
            print(f"        n={nn:>3}: 乘子 {mm_:>5.2f}　thr@l* {t_[LSTAR]:.4f}"
                  f"　{'✅ 可越过' if t_[LSTAR] < pv_m else '❌ 仍不可越过'}")
        # 早层是否也越过(决定 onset 是否恰好落在 l*)
        t_now, _ = thr_at_n(mu[m], sd[m], tot_m)
        for lstar2 in sorted(res):
            prof2 = res[lstar2][m][4]          # peak 在 l*=lstar2 档的**跨种子均值剖面**
            early = [j for j in range(lstar2) if prof2[j] > t_now[j]]
            print(f"        l*={lstar2}: 早层(l<{lstar2})中越过当前阈值的层 {early or '无'}"
                  f"　⇒ onset 若越过 l* 则应恰为 {lstar2}")
        print("     ⚠️ mean/sd 本身由 n=%d 估出,故上述 n 是**量级估计**;" % tot_m)
        print("        扩种子只收紧 H0 估计,**不改判据**。")

    # ---- 阈值无关的判别仪器:配对响应剖面 ----
    print(f"\n{'-' * 100}\n配对响应剖面(**阈值无关**,不需要任何 H0 参照)\n{'-' * 100}")
    print("peak(l*) 与 flat_bg 的唯一差别是第 l* 层增强(x9 vs x0.273),")
    print("⇒ 同种子配对 diff 就是『对第 l* 层单独加预算』的响应剖面。")
    paired_response(runs)


if __name__ == "__main__":
    main()
