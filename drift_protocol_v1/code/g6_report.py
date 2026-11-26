"""
g6_report.py
============
G6（真实模型逐层定位）分析，按 `17_两篇新文献的影响评估.md` §3.3 的**事先判据**。

两条关键设计
------------
1. **onset 在分析时重算**，参照集与运行时的 `--null-json` 解耦 ⇒ 增加参照运行后
   不必重跑实验，只需重跑本脚本。
2. **参照必须与对比度匹配**：`bg`（×3 增强）用 `uniform`（×1）当 H0；
   `bg10`（×10 增强）用 `uniform10`（全层 ×10）当 H0。
   否则阈值与条件不同强度，判据 3 失去意义。
   `clean` 的零假设是"无漂移"（`no-drift` 剖面恰为 0）⇒ 阈值 $10^{-6}$。
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")
METRICS = ("cca", "cka")
ZERO_THR = 1e-6
TAIL = 0.00135          # 3σ 单侧名义尾部概率（用于小样本预测区间乘子）
# 参照必须**预算匹配**：bg 的总学习率 = 3w + 9×1（w 为增强倍数），
# 均匀等价乘子 = (3w+9)/12。w=3 → 1.5；w=10 → 3.25。
# 直接用 uniform（×1，预算 12）当 bg10 的参照会混入"总预算差异"——
# 这正是 λ 工作里必须用**预算匹配的均匀 λ** 当基线同一个道理。
NULL_OF = {"bg": "uniform_bm3", "bg10": "uniform_bm10",
           "peak": "uniform",
           "uniform": "uniform", "uniform10": "uniform10",
           "uniform_bm3": "uniform_bm3", "uniform_bm10": "uniform_bm10"}
# peak 的预算 = 1×9 + 11×(3/11) = 12，**与 uniform ×1 的预算相同**
# ⇒ `uniform` 就是它的预算匹配参照（n=12，乘子 4.01，检验力足）。
# 这是 peak 优于"继续推对比度"的第二个理由：零参照新增。
TARGET_CONDS = ("bg", "bg10", "peak")
COND_LABEL = {"bg": "分布式 ×3", "bg10": "分布式 ×10",
              "peak": "峰值分配 ×9（预算匹配）"}
REF_CONDS = ("uniform", "uniform10", "uniform_bm3", "uniform_bm10")
# 注意：条件 `flat_bg`（§7.6 的**匹配背景参照**，全层 ×3/11）**不在**本脚本的
# 参照/目标清单里——它不是用来做 onset 判定的参照，而是一件**独立仪器**的输入。
# 它的判定由 `code/flat_bg_report.py` 负责（阈值口径 + 阈值无关的配对响应剖面）。
# 把它排除在外是**有意的**：避免它的 3 个种子被误加进任何 H0 阈值估计。


def load():
    out = []
    for p in sorted(glob.glob(os.path.join(RESULT_DIR, "g6_*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if "metrics" in d:
            out.append(d)
    return out


def prof(d, m):
    return np.asarray(d["metrics"][m]["profile"], float)


def first_over(p, thr):
    h = np.where(np.asarray(p, float) > np.asarray(thr, float))[0]
    return int(h[0]) if len(h) else None


def thr_from(runs, cond, exclude_tag=None):
    """H0 阈值 = mean + **小样本预测区间**乘子 × sd。

    为什么不能固定用 3
    ------------------
    阈值要对"**一个新的、同分布的运行**"设界，而不是对均值的标准误设界。
    参照只有 $n$ 个时 sd 本身是估出来的，正确乘子是

        $t_{1-p,\\,n-1}\\sqrt{1+1/n}$

    （含 $\\sqrt{1+1/n}$ 的预测区间项）。固定用 3 在 $n=3$ 时严重过紧：
    实测留一法假阳性 3/3（100%）——那不是"发现"，是阈值口径错误。

    $p$ 取 $0.00135$（3σ 单侧名义尾部）。
    """
    from scipy.stats import t as tdist

    out, mult, n = {}, float("nan"), 0
    for m in METRICS:
        rs = np.array([prof(d, m) for d in runs
                       if d["condition"] == cond and d["tag"] != exclude_tag])
        n = len(rs)
        if n == 0:
            out[m] = None
            continue
        mu = rs.mean(0)
        if n < 2:
            out[m] = np.full_like(mu, np.inf)
            continue
        sd = rs.std(0, ddof=1)
        mult = float(tdist.ppf(1 - TAIL, n - 1) * np.sqrt(1 + 1 / n))
        out[m] = mu + mult * sd
    return out, mult, n


def onset_for(d, runs, m):
    """按条件选匹配的零假设。"""
    c = d["condition"]
    if c == "clean":
        return first_over(prof(d, m), np.full(12, ZERO_THR))
    ref = NULL_OF.get(c)
    if ref is None:
        return None
    thr, _, _ = thr_from(runs, ref)
    return first_over(prof(d, m), thr[m]) if thr.get(m) is not None else None


def boost_mult(d):
    b = d.get("boost")
    return None if not b else max(float(v) for v in b.values())


def main():
    runs = load()
    if not runs:
        print("没有 g6_*.json")
        return
    print("=" * 108)
    print(f"G6 逐层定位　共 {len(runs)} 次运行")
    for c in sorted({d["condition"] for d in runs}):
        print(f"  条件 {c:<10} {sum(1 for d in runs if d['condition'] == c):>3} 次")
    print("=" * 108)

    # ---- [0] 全部运行 ----
    print(f"\n[0] 全部运行（onset 用**匹配的**零假设重算）")
    hdr = (f"  {'tag':<32}{'条件':<11}{'真值':>7}{'倍数':>6}"
           + "".join(f"{m+':onset':>11}{m+':am':>7}" for m in METRICS))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for d in runs:
        tr = d.get("truth_range")
        trs = "—" if tr is None else f"{tr[0]}-{tr[1]}"
        bm = boost_mult(d)
        row = (f"  {d['tag']:<32}{d['condition']:<11}{trs:>7}"
               f"{(f'x{bm:g}' if bm else '—'):>6}")
        for m in METRICS:
            row += f"{str(onset_for(d, runs, m)):>11}{int(np.argmax(prof(d, m))):>7}"
        print(row)

    # ---- [1] clean ----
    from scipy.stats import binomtest
    cl = [d for d in runs if d["condition"] == "clean"]
    print(f"\n{'=' * 108}\n[1] clean：局部注入（零假设 = 无漂移，阈值 1e-6）\n{'=' * 108}")
    print("  ⚠️ 本节的 onset 走**固定地板 ZERO_THR=1e-6**（`onset_for` 里 `clean` 的显式分支），")
    print("     **不是**匹配 H0。而 `clean` 只对 l>=l* 挂 LoRA ⇒ l<l* 逐位不变、剖面恒 0")
    print("     ⇒ onset **必等于 l***，是 `clean` 定义的**同义反复**，不含定位能力信息。")
    print("     匹配 H0 口径（`uniform` 的 mu+mult*sd）与可测率见 `code/_g6_h0conv.py`")
    print("     与 note 18 §8.5.1d / §8.5.1h：规范口径（TAIL=0.00135、乘子 4.007）下")
    print("     `cca` 36/36 → **9/36**（可测 11/36）、`cka` → **3/36**（可测 4/36）、")
    print("     `cka_vis` → **2/36**（可测 7/36）。首次记录误用偏宽口径（乘子 2.291）得 11/36，已更正。")
    print("     ⇒ 本节读数只能作**管线健全性对照**；正文禁止引用为定位结果。")
    for m in METRICS:
        rows = [(d["tag"], d["truth_range"][0], onset_for(d, runs, m))
                for d in cl]
        for t, lo, o in rows:
            am = int(np.argmax(prof(next(x for x in cl if x["tag"] == t), m)))
            print(f"  [{m}] {t:<22}真值 {lo:>2}  onset {str(o):>4} "
                  f"{'✅' if o == lo else '❌'}   argmax {am:>2} "
                  f"{'✅' if am == lo else '❌'}")
        hn = sum(1 for _, lo, o in rows if o == lo)
        an = sum(1 for t, lo, _ in rows
                 if int(np.argmax(prof(next(x for x in cl if x["tag"] == t),
                                       m))) == lo)
        p = binomtest(hn, len(rows), 1 / 12, alternative="greater").pvalue
        print(f"  ⇒ {m}: onset {hn}/{len(rows)}，argmax {an}/{len(rows)}，"
              f"随机 1/12，单侧 p={p:.2e}")

    # ---- [2] H0 留一法（判据 3） ----
    print(f"\n{'=' * 108}\n[2] H0 留一法：虚假 onset 是否超出名义水平")
    print("    阈值 = mean + t(1-p, n-1)·sqrt(1+1/n)·sd（**预测区间**，p=0.00135）")
    print("    固定用 3 在 n=3 时严重过紧——实测假阳性 100%，那是口径错误不是发现")
    print("=" * 108)
    sp_all = {}
    for cond in REF_CONDS:
        urs = [d for d in runs if d["condition"] == cond]
        if len(urs) < 3:
            print(f"\n  [{cond}] 参照不足（{len(urs)} 个）")
            continue
        _, mult, n = thr_from(runs, cond)
        print(f"\n  [{cond}] 参照 {n} 个，乘子 {mult:.2f}（固定 3 的话过紧），留一法：")
        for m in METRICS:
            sp = []
            for d in urs:
                thr, _, _ = thr_from(runs, cond, exclude_tag=d["tag"])
                o = first_over(prof(d, m), thr[m])
                if o is not None:
                    sp.append((d["tag"], o))
            p = binomtest(len(sp), len(urs), 0.035,
                          alternative="greater").pvalue
            print(f"    {m}: 虚假 {len(sp)}/{len(urs)}"
                  f"（{len(sp)/len(urs)*100:.0f}%，名义期望 ≈1.6%，单侧 p={p:.3f}）"
                  + (f"  触发于 {sp}" if sp else ""))
            sp_all[(cond, m)] = (len(sp), len(urs), p)

    # ---- [3] 各干预档：onset 能否定位 ----
    print(f"\n{'=' * 108}\n[3] 各干预档：onset 能否定位真值层/区间\n{'=' * 108}")
    for cond in TARGET_CONDS:
        bg = [d for d in runs if d["condition"] == cond]
        if not bg:
            continue
        print(f"\n  [{cond}] {COND_LABEL.get(cond, cond)}　{len(bg)} 次运行"
              f"（零假设 = {NULL_OF[cond]}）")
        hdr = (f"    {'tag':<30}{'真值':>7}"
               + "".join(f"{m+':onset':>10}{'区间':>6}{'精确':>6}" for m in METRICS))
        print(hdr)
        print("    " + "-" * (len(hdr) - 4))
        for d in bg:
            lo, hi = d["truth_range"]
            row = f"    {d['tag']:<30}{f'{lo}-{hi}':>7}"
            for m in METRICS:
                o = onset_for(d, runs, m)
                row += (f"{str(o):>10}"
                        f"{('是' if o is not None and lo <= o <= hi else '否'):>6}"
                        f"{('是' if o == lo else '否'):>6}")
            print(row)
        for m in METRICS:
            inr = sum(1 for d in bg
                      if (o := onset_for(d, runs, m)) is not None
                      and d["truth_range"][0] <= o <= d["truth_range"][1])
            ex = sum(1 for d in bg
                     if onset_for(d, runs, m) == d["truth_range"][0])
            print(f"    {m}: 落在区间 {inr}/{len(bg)}；精确命中起点 {ex}/{len(bg)}")
        print("    随机基线：落在区间 3/12=25%；精确 1/12=8.3%")

    # ---- [3c] peak 的预注册判定（防事后解释） ----
    #
    # 判据逐字取自 note 18 §7.2（peak 设计预注册）：
    #   恢复   = 某剖面精确命中 **≥2/3 种子**，且 **两剖面同向**
    #   未恢复 = 两剖面合计精确 0/6
    #   中间态 = 报原始值，触发边界扫描 peakedness {×3,×6,×9}
    #
    # ⚠️ 修正记录：本段此前的实现是 `per[m] >= 1 and per[m] >= 1`（各剖面仅需
    #    1/6 命中即判"恢复"），**显著宽于 note 18 §7.2 写定的 ≥2/3**。
    #    预注册是跑之前写定的口径，代码必须服从它，不能反过来。
    #    下面按 **每个目标层分别**统计（l*=4 三种子、l*=8 三种子），
    #    因为"≥2/3 种子"只有在单目标层的分母上才有意义。
    pk = [d for d in runs if d["condition"] == "peak"]
    if pk:
        print(f"\n{'=' * 108}\n[3c] peak 预注册判定（**跑之前写定**，防事后解释）")
        print("     恢复   = 某剖面精确命中 ≥2/3 种子，且两剖面同向")
        print("     未恢复 = 两剖面合计精确 0/6")
        print("     中间态 = 报原始值，触发边界扫描 peakedness {×3,×6,×9}")
        print("     ⚠️ 判据逐字取自 note 18 §7.2；本段旧实现（各剖面 ≥1 即恢复）"
              "宽于预注册，已修正")
        print("=" * 108)
        # 按目标层分组
        by_target = {}
        for d in pk:
            by_target.setdefault(int(d["truth_range"][0]), []).append(d)
        per_layer = {}
        for lstar in sorted(by_target):
            ds = sorted(by_target[lstar], key=lambda x: x["seed"])
            print(f"\n    目标层 l*={lstar}　{len(ds)} 个种子（预注册需 ≥2/3）")
            per_layer[lstar] = {}
            for m in METRICS:
                ons = [onset_for(d, runs, m) for d in ds]
                hits = sum(1 for o, d in zip(ons, ds)
                           if o == d["truth_range"][0])
                per_layer[lstar][m] = (hits, len(ds), ons)
                print(f"      [{m}] 逐个 onset {ons}　精确 {hits}/{len(ds)}"
                      f"  {'≥2/3 ✅' if hits * 3 >= 2 * len(ds) else '<2/3 ❌'}")
        # 合计（用于"未恢复 0/6"这一支）
        tot = sum(per_layer[l][m][0] for l in per_layer for m in METRICS)
        den = sum(per_layer[l][m][1] for l in per_layer for m in METRICS)
        # 恢复判定：逐目标层
        strong = [l for l in per_layer
                  if all(per_layer[l][m][0] * 3 >= 2 * per_layer[l][m][1]
                         for m in METRICS)]
        weak = [l for l in per_layer
                if any(per_layer[l][m][0] * 3 >= 2 * per_layer[l][m][1]
                       for m in METRICS)
                and all(per_layer[l][m][0] >= 1 for m in METRICS)
                and l not in strong]
        print(f"\n    合计精确 {tot}/{den}")
        if tot == 0:
            print(f"    ⇒ **未恢复**（两剖面合计精确 0/{den}）"
                  f"——任何分布式成分都摧毁定位，定律取最强版")
        elif strong:
            print(f"    ⇒ **恢复（强）**：目标层 {strong} 上两剖面均 ≥2/3 且同向"
                  f"⇒ 定位相变存在，定律加限定'增强**分散在区间上**时失效'")
        elif weak:
            print(f"    ⇒ **恢复（弱/同向）**：目标层 {weak} 上一剖面 ≥2/3、"
                  f"另一剖面同层 ≥1 ⇒ 方向一致但未达预注册强度，"
                  f"报为**部分恢复**，不进正文强主张")
        else:
            print(f"    ⇒ **中间态**（无目标层达成 ≥2/3 同向）"
                  f"——如实报原始值，触发边界扫描以定位相变点")
        print("    ⚠️ 同时必须看 §[4] 的配对 diff：**定位恢复 ≠ 幅度恢复**。")

    # ---- [3b] 稳健性：换成检验力足够的参照 ----
    print(f"\n{'=' * 108}\n[3b] 稳健性：改用 `uniform`（n=12，乘子小、**检验力足**）当参照")
    print("     该参照**非预算匹配**，且 bg 的总学习率更高 ⇒ 偏向'检出' bg。")
    print("     若这样仍不定位，则结论不依赖预算匹配那套宽阈值。")
    print("=" * 108)
    for cond in TARGET_CONDS:
        bg = [d for d in runs if d["condition"] == cond]
        if not bg:
            continue
        thr, mult, n = thr_from(runs, "uniform")
        print(f"\n  [{cond}] 参照 uniform n={n} 乘子 {mult:.2f}")
        for m in METRICS:
            ons = [first_over(prof(d, m), thr[m]) for d in bg]
            inr = sum(1 for d, o in zip(bg, ons)
                      if o is not None
                      and d["truth_range"][0] <= o <= d["truth_range"][1])
            ex = sum(1 for d, o in zip(bg, ons)
                     if o == d["truth_range"][0])
            print(f"    {m}: onset {ons}  ⇒ 落在区间 {inr}/{len(bg)}；"
                  f"精确 {ex}/{len(bg)}")

    # ---- [4] 发现 4：剖面不是干预强度的可加读出（按对比度分组） ----
    print(f"\n{'=' * 108}\n[4] 发现 4：diff = profile(bg) − profile(同种子 uniform)\n{'=' * 108}")
    uni_by = {}
    for d in runs:
        if d["condition"] in REF_CONDS:
            uni_by[(d["condition"], d["seed"])] = d
    groups = {}
    for d in runs:
        if d["condition"] in TARGET_CONDS:
            groups.setdefault((d["condition"], tuple(d["truth_range"])),
                              []).append(d)
    summary4 = {}
    for (cond, rng), ds in sorted(groups.items()):
        lo, hi = rng
        bm = boost_mult(ds[0])
        ucond = NULL_OF[cond]
        print(f"\n  [{cond}] 区间 {lo}-{hi}，对比度 ×{bm:g}，参照 {ucond}，"
              f"{len(ds)} 个种子")
        for m in METRICS:
            diffs = []
            print(f"    [{m}]")
            for d in ds:
                u = uni_by.get((ucond, d["seed"]))
                if u is None:
                    print(f"      seed {d['seed']}: 缺同种子参照，跳过")
                    continue
                dv = prof(d, m) - prof(u, m)
                diffs.append(dv)
                bl = dv[lo:hi + 1]
                rest = np.delete(dv, np.arange(lo, hi + 1))
                print(f"      seed {d['seed']} 起点层 diff {dv[lo]:+.4f}；"
                      f"区间均值 {bl.mean():+.4f} vs 其余 {rest.mean():+.4f}"
                      f" ⇒ {'区间更大' if bl.mean() > rest.mean() else '**区间不更大**'}")
            if not diffs:
                continue
            diffs = np.array(diffs)
            pos_start = int((diffs[:, lo] > 0).sum())
            pos_bl = int((diffs[:, lo:hi + 1].mean(1) > 0).sum())
            print(f"      跨种子均值 " + " ".join(f"{v:+.4f}" for v in diffs.mean(0)))
            print(f"      ⇒ 起点层 diff>0：**{pos_start}/{len(diffs)}**；"
                  f"区间均值 diff>0：{pos_bl}/{len(diffs)}")
            summary4[f"{cond}_{lo}-{hi}_{m}"] = {
                "boost": bm, "n_seeds": len(diffs),
                "pos_start": pos_start, "pos_range_mean": pos_bl,
                "mean_diff": diffs.mean(0).tolist()}

    # ×3 vs ×10 对照
    print(f"\n  === 对比度对照（发现 4 的核心：提高强度是否让该处漂移变大）===")
    print(f"  {'组':<22}{'起点层 diff>0':>16}{'区间均值 diff>0':>18}")
    for k, v in sorted(summary4.items()):
        a = f"{v['pos_start']}/{v['n_seeds']}"
        b = f"{v['pos_range_mean']}/{v['n_seeds']}"
        print(f"  {k:<22}{a:>16}{b:>18}")
    print("  读法：若'更多干预 ⇒ 更多漂移'成立，起点层应为 N/N（全部为正）。")

    # ---- [5] 判据 ----
    print(f"\n{'=' * 108}\n[5] 事先判据核对\n{'=' * 108}")
    if cl:
        for m in METRICS:
            hn = sum(1 for d in cl if onset_for(d, runs, m) == d["truth_range"][0])
            an = sum(1 for d in cl
                     if int(np.argmax(prof(d, m))) == d["truth_range"][0])
            p = binomtest(hn, len(cl), 1 / 12, alternative="greater").pvalue
            print(f"  判据1/2 [{m}]：onset {hn}/{len(cl)}（p={p:.2e}），"
                  f"argmax {an}/{len(cl)}")
    for (cond, m), (k, n, p) in sorted(sp_all.items()):
        print(f"  判据3 [{cond}/{m}]：虚假 {k}/{n}，"
              f"vs 理论 3.5% 单侧 p={p:.3f} ⇒ "
              f"{'✅ 与名义水平相符' if p > 0.05 else '❌ 超标'}")
    seeds_per_l = {}
    for d in cl:
        seeds_per_l.setdefault(d["truth_range"][0], set()).add(d["seed"])
    mx = max((len(v) for v in seeds_per_l.values()), default=0)
    print(f"  判据4：每个 l* 的种子数最多 {mx} ⇒ "
          f"{'✅' if mx >= 2 else '⚠️ 不足'}")
    for cond in TARGET_CONDS:
        bg = [d for d in runs if d["condition"] == cond]
        if not bg:
            continue
        for m in METRICS:
            inr = sum(1 for d in bg
                      if (o := onset_for(d, runs, m)) is not None
                      and d["truth_range"][0] <= o <= d["truth_range"][1])
            print(f"  [{cond}/{m}] 分布式档落在区间 {inr}/{len(bg)} "
                  f"（随机 25%）")

    q = os.path.join(RESULT_DIR, "g6_summary.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump({"n_runs": len(runs),
                   "conditions": {c: sum(1 for d in runs
                                         if d["condition"] == c)
                                  for c in sorted({d["condition"]
                                                   for d in runs})},
                   "finding4": summary4,
                   "runs": {d["tag"]: {
                       "condition": d["condition"], "seed": d["seed"],
                       "truth": d.get("truth_range"), "boost": d.get("boost"),
                       "onset": {m: onset_for(d, runs, m) for m in METRICS},
                       "argmax": {m: int(np.argmax(prof(d, m)))
                                  for m in METRICS},
                       "val_t1": d.get("val_t1")}
                       for d in runs}}, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")


if __name__ == "__main__":
    main()
