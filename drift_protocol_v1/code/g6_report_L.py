"""
g6_report_L.py
==============
ViT-L/14 跨深度扩展的分析与**预注册判定**（判据见 note 18 §8.5，写定于运行之前）。

四件事
------
1. **P1** 局部档仍精确：`clean` 档三条主剖面 onset 精确命中 $l^*$，每剖面 ≥9/10;
2. **P2** 阳性对照干净：`clean` 档 `ckatxt`/`dyy`（文本塔冻结）剖面最大值 $<10^{-6}$;
3. **P3** 分布式档失效应更彻底：`bg` 的 onset 落在真值区间 0/4;
4. **P4** 定向预测：归一化漂移重心偏移 $\\Delta=\\tilde c-\\tilde c_{\\text{inj}}$
   与宽度 $\\sigma$ 在 **L/14 vs B/32** 的**归一化注入位置匹配**档上比较，**三分支**判定。

P4 的对照口径
-------------
只用**两件在两模型上都存在的仪器**，避免拿不同仪器互比:
* 单塔视觉 checkpoint-CKA：B/32 的 `cka_vis` ↔ L/14 的 `ckavis`;
* 双塔 CCA：B/32 的 `metrics.cca` ↔ L/14 的 `metrics.cca`（都只覆盖 0–11）。

B/32 侧用**全部 12 个注入层 × 3 种子**（36 次运行）给出
$\\Delta(\\tilde c_{\\text{inj}})$ 曲线，再在 L/14 的 5 个注入位置**线性插值**比较。
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
ROOT = os.path.dirname(_HERE)
# 允许测试时用环境变量指向别处（供 code/_test_report_L_bg.py 演练 bg 分支）；
# 正常运行时就是 <root>/results，不受影响。
RESULT_DIR = os.environ.get("G6_RESULTS_DIR") or os.path.join(ROOT, "results")

MAIN = ("cca", "ckavis", "dxx")       # 三条主剖面
CTRL = ("ckatxt", "dyy")              # 两条阳性对照（文本塔冻结）
ZERO_THR = 1e-6
TAIL = 0.00135
LSTARS_L = (0, 6, 12, 18, 23)
SEEDS_L = (20261002, 20261011)


def load_L():
    out = []
    for p in sorted(glob.glob(os.path.join(RESULT_DIR, "g6L_*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("condition") == "smoke":
            continue
        out.append(d)
    return out


def load_B32():
    """B/32 的 clean 运行（12 层 × 3 种子）。层号写在 tag 里。"""
    out = []
    for p in sorted(glob.glob(os.path.join(RESULT_DIR, "g6_g6_clean*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("condition") != "clean":
            continue
        out.append(d)
    return out


def prof(d, key):
    return np.asarray(d["metrics"][key]["profile"], float)


def prof_b32(d, key):
    if key == "ckavis":
        return np.asarray(d["cka_vis"], float)
    return np.asarray(d["metrics"][key]["profile"], float)


def com(p, L):
    """归一化漂移重心与宽度。"""
    p = np.asarray(p, float)
    x = np.arange(len(p)) / (L - 1)
    s = p.sum()
    if s <= 0:
        return float("nan"), float("nan")
    c = float((x * p).sum() / s)
    sig = float(np.sqrt(((x - c) ** 2 * p).sum() / s))
    return c, sig


def onset(p, thr):
    h = np.where(np.asarray(p, float) > np.asarray(thr, float))[0]
    return int(h[0]) if len(h) else None


def thr_from(runs, key, exclude_tag=None):
    from scipy.stats import t as tdist
    rs = np.array([prof(d, key) for d in runs
                   if d["condition"] == "uniform" and d["tag"] != exclude_tag])
    if len(rs) < 2:
        return None, float("nan"), len(rs)
    mu, sd = rs.mean(0), rs.std(0, ddof=1)
    mult = float(tdist.ppf(1 - TAIL, len(rs) - 1) * np.sqrt(1 + 1 / len(rs)))
    return mu + mult * sd, mult, len(rs)


def main():
    L14 = load_L()
    B32 = load_B32()
    print("=" * 104)
    print(f"G6-L/14 分析　共 {len(L14)} 次 L/14 运行"
          f"（B/32 clean 对照 {len(B32)} 次）")
    conds = {}
    for d in L14:
        conds.setdefault(d["condition"], []).append(d)
    for c in sorted(conds):
        print(f"  条件 {c:<12} {len(conds[c]):>3} 次")
    print("=" * 104)
    if not L14:
        print("没有 g6L_*.json")
        return

    clean = conds.get("clean", [])
    bg = conds.get("bg", [])
    uni = conds.get("uniform", [])

    # ---- [1] P1：clean 局部定位 ----
    print(f"\n{'=' * 104}\n[1] P1 局部档：onset 是否精确命中 l*（**两种口径并列**）")
    print("=" * 104)
    print("  ⚠️ 预注册口径缺陷（记录于 2026-10-01 11:56，**首个 clean L/14 结果产生之前**）：")
    print("     note 18 §8.5 的 P1 写作『三条主剖面在 5 个注入层 × 2 种子上 ≥9/10』，")
    print("     但 `cca` 是**双塔**剖面、受文本塔 12 层封顶 ⇒ 只覆盖 0–11；")
    print("     注入层 12/18/23（共 6 次运行）落在其量程之外，**不可能命中**。")
    print("     ⇒ 同时给出两种读数：**字面**（分母 10）与**量程受限**（分母仅含量程内运行）。")
    print("     缺陷本身与两种读数一并写入 note 18 §8.5.1，预注册原文不改。")
    print("  ⚠️ **口径缺陷（记录于 2026-10-01 13:5x，扫描 7/20、`uniform` 尚未落地之前）**：")
    print("     `clean` 档的 onset 用固定地板 ZERO_THR=1e-6，**不走匹配 H0**；")
    print("     而 `clean` 只对 l>=l* 挂 LoRA ⇒ l<l* 逐位不变、剖面恒 0 ⇒ onset **必等于 l***。")
    print("     ⇒ 该读数是 `clean` 定义的**同义反复**，只能作管线健全性对照（见 note 18 §8.5.1d）。")
    print("     故并列给出**匹配 H0 口径**（`uniform` 的 mu+mult*sd）与**可测率**：")
    print("     可测率本身随 l* 塌陷，这才是非平凡的读数。")
    p1 = {}
    p1r = {}
    p1h = {}
    for k in MAIN:
        hits, rows = 0, []
        nlayer = len(prof(clean[0], k)) if clean else 0
        thr_h, mult_h, n_uni = thr_from(uni, k)
        for d in sorted(clean, key=lambda x: (x["truth_range"][0], x["seed"])):
            lstar = d["truth_range"][0]
            p = prof(d, k)
            on = onset(p, np.full(len(p), ZERO_THR))
            onh = onset(p, thr_h) if thr_h is not None else None
            am = int(np.argmax(p))
            ok = on == lstar
            hits += int(ok)
            rows.append((lstar, d["seed"], on, am, ok, lstar <= nlayer - 1, onh))
        p1[k] = (hits, len(clean))
        need = 0.9 * len(clean) if clean else 0
        inr = [r for r in rows if r[5]]
        hits_in = sum(1 for r in inr if r[4])
        p1r[k] = (hits_in, len(inr))
        det = [r for r in rows if r[6] is not None]
        hit_h = sum(1 for r in rows if r[6] is not None and r[6] == r[0])
        det_in = [r for r in det if r[5]]
        hit_h_in = sum(1 for r in det_in if r[6] == r[0])
        p1h[k] = (hit_h, len(rows), len(det), hit_h_in, len(det_in))
        print(f"\n  [{k}]（{nlayer} 层；量程内运行 {len(inr)}/{len(rows)}；"
              f"匹配 H0：`uniform` n={n_uni}"
              + (f"，乘子 {mult_h:.3f}" if mult_h == mult_h else "，无参照")
              + "）")
        for lstar, sd, on, am, ok, cover, onh in rows:
            tag = "" if cover else "   ← 注入层在量程外"
            print(f"    l*={lstar:>2} seed {sd}　onset {str(on):>4} "
                  f"{'✅' if ok else '❌'}　argmax {am:>2} "
                  f"{'✅' if am == lstar else '❌'}　"
                  f"匹配H0 onset {str(onh):>4}"
                  f"{'（不可测）' if onh is None else (' ✅' if onh == lstar else ' ❌')}{tag}")
        v = ("✅ 成立" if hits >= need else "❌ 不成立"
             if clean else "—")
        print(f"    ⇒ 字面（ZERO 口径）　精确 {hits}/{len(clean)}（P1 门槛 ≥90%）{v}")
        if inr and len(inr) < len(rows):
            v2 = "✅ 成立" if hits_in >= 0.9 * len(inr) else "❌ 不成立"
            print(f"    ⇒ 量程受限（ZERO 口径）　精确 {hits_in}/{len(inr)}"
                  f"（分母只含量程内运行）{v2}")
        if det:
            byl = {}
            for lstar, sd, on, am, ok, cover, onh in rows:
                a, b = byl.get(lstar, (0, 0))
                byl[lstar] = (a + int(onh is not None), b + 1)
            bs = " ".join(f"{l}:{a}/{b}" for l, (a, b) in sorted(byl.items()))
            print(f"    ⇒ **匹配 H0 口径**　可测 {len(det)}/{len(rows)}，"
                  f"可测时命中 {hit_h}/{len(det)}"
                  + (f"；量程受限 可测 {len(det_in)}/{len(inr)}、命中 {hit_h_in}/{len(det_in)}"
                     if len(det_in) != len(det) else ""))
            print(f"       可测率 by l*：{bs}")
            print("       ⚠️ 该口径量的是**可检测性**（clean 能否与全层注入的 uniform 区分），")
            print("       不是定位精度；定位精度只在可测子集上有意义 ⇒ 两列必须并列报。")

    # ---- [2] P2：阳性对照 ----
    print(f"\n{'=' * 104}\n[2] P2 阳性对照：文本塔冻结 ⇒ `ckatxt`/`dyy` 必须 <1e-6")
    print("=" * 104)
    bad = []
    for k in CTRL:
        mx = 0.0
        for d in clean:
            mx = max(mx, float(np.max(prof(d, k))))
        flag = mx < ZERO_THR
        print(f"  [{k}] clean 档剖面最大值 {mx:.3e} ⇒ "
              f"{'✅ 干净' if flag else '❌ 超过阈值'}")
        if not flag:
            bad.append(k)
    print(f"  ⇒ P2 {'✅ 成立' if not bad else '❌ 失败：' + str(bad)}"
          f"（这两条是**实测地板**：不干净则整档读数作废）")

    # ---- [3] H0 留一（uniform 参照） ----
    print(f"\n{'=' * 104}\n[3] H0 留一法（`uniform` 参照）")
    print("=" * 104)
    if len(uni) < 2:
        print(f"  参照不足（{len(uni)} 个）⇒ `bg` 的 onset 无法判定")
    else:
        _, mult, n = thr_from(L14, MAIN[0])
        print(f"  参照 n={n}，乘子 {mult:.2f}（B/32 的 n=12 时为 4.01）")
        for k in MAIN:
            sp = []
            for d in uni:
                thr, _, _ = thr_from(L14, k, exclude_tag=d["tag"])
                if thr is None:
                    continue
                o = onset(prof(d, k), thr)
                if o is not None:
                    sp.append((d["tag"], o))
            print(f"    [{k}] 虚假 onset {len(sp)}/{len(uni)}"
                  + (f"  触发于 {sp}" if sp else ""))

    # ---- [4] P3：bg 分布式 ----
    print(f"\n{'=' * 104}\n[4] P3 分布式档：onset 是否落在真值区间（**参考性**：参照不预算匹配）")
    print("=" * 104)
    print("  同 P1 的量程提醒：`cca` 只覆盖 0–11 ⇒ 区间 {16–18} 对其必然 `onset=None`。")
    print("  ⚠️ 该缺陷与 §8.5.1 同源，**在数据集备齐之前记录**：若把这 2 个注定失败的对")
    print("     计入分母，会**替 P3 的『失效应更彻底』背书**（0 命中被免费凑出来）。")
    print("     ⇒ 与 P1 一致，同时给出**字面**（全部 3 剖面 × 4 次）与**量程受限**两种读数。")
    print("  ⚠️ 第三种分母（§8.5.1f，记录于 2026-10-01 14:0x，**bg 尚未落地**）：")
    print("     §8.5 的 P3 原文把分母写成 4（**逐运行**），而 §8.5.1b 的字面是 12（**逐运行×剖面**）")
    print("     ⇒ 本节把**三种聚合层级全部打印**：逐剖面 n/N、字面 N/12、量程受限 N/10、")
    print("     逐运行聚合（全中 / 任一）N/4。**任一单独引用都算口径不全**，判据取量程受限行。")
    print("  ⚠️⚠️ **参照不匹配（规则 R1；记录于 2026-10-01 13:5x，扫描 8/20、"
          "首个 bg 结果落地之前）**：")
    print("     本节的阈值只来自 `uniform`（全 24 层 ×1，**总预算 24**），")
    print("     而 L/14 的 `bg` 是区间层 ×3、区间外 ×1（**总预算 3×3+21×1 = 30，高出 25%**）。")
    print("     B/32 侧对这件干预用的是**预算匹配**参照（`NULL_OF={'bg':'uniform_bm3',"
          "'bg10':'uniform_bm10'}`，见 code/g6_report.py:33）。")
    print("     实测（note 18 §8.5.2d）：同一批 `bg` 运行，只换参照，`cca` 的『落在区间』")
    print("     从 **0/6**（×1 参照）跳到 **3/6**（预算匹配参照）；`bg10/cca` 甚至 4/6 → 3/6 → 0/6")
    print("     （×1 / bm10 / ×10 三种参照）。⇒ **该统计量由参照选择决定，不能单独作结论。**")
    print("     参照稳健的只有：①『onset 恰等于区间起点』（实测**全 0**）；② `cka` 的阴性。")
    print("     ⇒ L/14 的分布式档以**阈值无关的配对响应剖面**为主仪器（note 18 §8.6.3b + R3），")
    print("       本节数字一律标注为**参考性**。")
    if not bg:
        print("  没有 bg 运行")
    else:
        for k in MAIN:
            thr, mult, n = thr_from(L14, k)
            inr, ex, ons = 0, 0, []
            vis = 0
            for d in sorted(bg, key=lambda x: (x["truth_range"][0], x["seed"])):
                lo, hi = d["truth_range"]
                Lk = len(prof(d, k))
                vis_b = lo <= Lk - 1          # 区间起点是否在该剖面量程内
                p = prof(d, k)
                o = onset(p, thr) if thr is not None else None
                ons.append((lo, hi, o, vis_b))
                if o is not None and lo <= o <= hi:
                    inr += 1
                if o == lo:
                    ex += 1
                vis += int(vis_b)
            print(f"\n  [{k}] 参照乘子 {mult:.2f}　量程 {len(prof(bg[0], k))} 层"
                  f"　可测运行 {vis}/{len(bg)}")
            for lo, hi, o, vis_b in ons:
                tag = "落在区间" if (o is not None and lo <= o <= hi) else "否"
                if not vis_b:
                    tag += "　⚠️ 区间起点在量程外 ⇒ 该次对 {k} 结构性不可测"
                print(f"    区间 {lo}-{hi}　onset {str(o):>4}　{tag}")
            if vis:
                print(f"    ⇒ 落在区间　本剖面 {inr}/{len(bg)} 次"
                      f"（逐剖面口径：分母 = `bg` 运行次数）；量程受限 {inr}/{vis}")
            else:
                print(f"    ⇒ 落在区间　本剖面 {inr}/{len(bg)} 次；量程受限 —— 不可测")
        # 汇总：字面 vs 量程受限（§8.5.1b）＋ 逐运行聚合（§8.5.1f）
        tot_in = tot_n = 0
        tot_r = tot_nr = 0
        per_run_all, per_run_any, per_run_n = 0, 0, 0
        for d in sorted(bg, key=lambda x: (x["truth_range"][0], x["seed"])):
            lo, hi = d["truth_range"]
            run_hits, run_meas = [], 0
            for k in MAIN:
                thr = thr_from(L14, k)[0]
                Lk = len(prof(d, k))
                o = onset(prof(d, k), thr) if thr is not None else None
                hit = int(o is not None and lo <= o <= hi)
                tot_n += 1
                tot_in += hit
                if lo <= Lk - 1:
                    tot_nr += 1
                    tot_r += hit
                    run_meas += 1
                    run_hits.append(hit)
            if run_meas:
                per_run_n += 1
                per_run_all += int(all(run_hits))
                per_run_any += int(any(run_hits))
        print(f"\n  ⇒ P3 字面（3 剖面 × {len(bg)} 次）{tot_in}/{tot_n}"
              + ("　✅ 0 命中" if tot_in == 0 else f"　❌ 出现命中 {tot_in}"))
        print(f"     P3 量程受限 {tot_r}/{tot_nr}"
              + ("　✅ 0 命中" if tot_r == 0 else f"　❌ 出现命中 {tot_r}")
              + "　← 这一行才是判据：分母只含该剖面量程内的运行")
        print(f"     P3 逐运行聚合（§8.5.1f，对齐 §8.5 原文的 0/4 口径）："
              f"全中 {per_run_all}/{per_run_n}（该次运行的全部量程内剖面都落在区间）"
              f"；任一 {per_run_any}/{per_run_n}"
              + "　← 两个口径都报，避免事后挑一个")

    # ---- [5] P4：定向预测 ----
    print(f"\n{'=' * 104}\n[5] P4 定向预测：归一化重心偏移 Δ 与宽度 σ（L/14 vs B/32）")
    print("=" * 104)
    print("  ⚠️ regime 匹配（记录于 2026-10-01，**在 P4 数据齐备之前**）：")
    print("     B/32 的 `clean` 是**双塔**注入：`code/g6_localize.py:104`–`:105` 两次 walk")
    print("     （visual / transformer）均无条件执行；实测 `g6_g6_clean_s20261002_l1`")
    print("     的 `cka_txt` 最大 **0.551**（非零 ⇒ 文本塔确实被 LoRA）。")
    print("     而 L/14 的 `clean` 是**视觉塔单塔**注入（note 18 §8.3 有意选择）；")
    print("     实测 `g6L_clean_l0_s20261002` 的 `ckatxt` 最大 **1.7e-14**（文本塔冻结）。")
    print("     ⇒ 两模型的 clean **不是同一注入 regime**：**只有 `ckavis`/`cka_vis` 匹配**")
    print("       （单塔视觉、注入点同为视觉块 l*）；`cca` 一侧含文本塔漂移、另一侧不含，")
    print("       **该行按『不匹配』解读，不作 P4 判据**。")
    print("     附带事实：B/32 的 `metrics['cka']` = (`cka_vis`+`cka_txt`)/2")
    print("       （层 2/5/6 数值均吻合）⇒ B/32 头条的 cka 是**双塔均值**，")
    print("       与 L/14 的 `ckavis` 不同口径，故本段一律取 `cka_vis`。")
    pairs = (("ckavis", "ckavis"), ("cca", "cca"))
    for kL, kB in pairs:
        mism = (kL == "cca")
        print(f"\n  === 仪器 {kL}（B/32 侧={kB}）"
              + ("　⚠️ regime 不匹配，仅作参考" if mism else "　✅ regime 匹配") + " ===")
        Lb = len(prof_b32(B32[0], kB)) if B32 else 0
        Ll = len(prof(clean[0], kL)) if clean else 0
        if not B32 or not clean:
            print("    缺一侧数据，跳过")
            continue
        # B/32: 逐层 Δ(c_inj)（3 种子均值）
        bx, bd, bs = [], [], []
        for lstar in range(Lb):
            ds = [d for d in B32 if d["truth_range"][0] == lstar]
            if not ds:
                continue
            cs, ss = [], []
            for d in ds:
                c, s = com(prof_b32(d, kB), Lb)
                cs.append(c - lstar / (Lb - 1))
                ss.append(s)
            bx.append(lstar / (Lb - 1))
            bd.append(float(np.mean(cs)))
            bs.append(float(np.mean(ss)))
        bx, bd, bs = map(np.array, (bx, bd, bs))
        print(f"    B/32  Δ(c_inj) 曲线（{len(bx)} 个注入层 × 均值）")
        print("      c_inj " + " ".join(f"{v:6.3f}" for v in bx))
        print("      Δ     " + " ".join(f"{v:+6.3f}" for v in bd))
        print("      σ     " + " ".join(f"{v:6.3f}" for v in bs))
        # L/14: 逐注入层
        print(f"    L/14（{Ll} 层）")
        verd = []
        for lstar in sorted({d["truth_range"][0] for d in clean}):
            if lstar > Ll - 1:
                print(f"      l*={lstar:>2}　注入层在 {kL} 量程（{Ll} 层）之外 ⇒ 跳过"
                      f"（该仪器对此注入层不可见）")
                continue
            ds = [d for d in clean if d["truth_range"][0] == lstar]
            cs, ss = [], []
            for d in ds:
                c, s = com(prof(d, kL), Ll)
                cs.append(c - lstar / (Ll - 1))
                ss.append(s)
            cL, sL = float(np.mean(cs)), float(np.mean(ss))
            cinj = lstar / (Ll - 1)
            bdi = float(np.interp(cinj, bx, bd))
            bsi = float(np.interp(cinj, bx, bs))
            dlt = cL - bdi
            vac = (lstar == Ll - 1)
            branch = ("L/14 更大" if dlt > 0.01 else
                      "L/14 更小" if dlt < -0.01 else "相当")
            # 预注册的三分支规则按 5 个注入层计数 ⇒ 末层仍计入 verd（其
            # 字面分支是"相当"），只额外打印结构性提醒，不偷改分母。
            verd.append(branch)
            print(f"      l*={lstar:>2} (c_inj={cinj:.3f})　Δ_L={cL:+.4f}　"
                  f"Δ_B(插值)={bdi:+.4f}　差 {dlt:+.4f} ⇒ {branch}"
                  f"　| σ_L={sL:.4f} σ_B={bsi:.4f}"
                  + ("　⚠️ 注入层=末层 ⇒ 剖面只能落在末层，Δ 恒为 0，"
                     "该点对三分支无鉴别力" if vac else ""))
        n_big = verd.count("L/14 更大")
        n_sml = verd.count("L/14 更小")
        if len(verd) < 3:
            r = (f"**不适用**（有效注入层只有 {len(verd)} 个 < 3）⇒ "
                 f"§8.5 的三分支规则按定义无法触发，**本次不给出分支判定**，"
                 f"只报逐点分支：{verd}")
        elif n_big > n_sml and n_big >= 3:
            r = "**Δ(L/14) > Δ(B/32)**：累积效应随层数**绝对增强**"
        elif n_sml > n_big and n_sml >= 3:
            r = ("**Δ(L/14) < Δ(B/32)**：归一化前锋反而更早 ⇒ "
                 "**累积不是主因**，§8.3 机制解释须改写")
        else:
            r = ("**Δ(L/14) ≈ Δ(B/32)**：**归一化累积律**——Δ 是剩余深度的恒定比例 "
                 "（比\"更大\"更强：无量纲、可跨模型迁移）")
        print(f"    ⇒ {r}")

    print(f"\n{'=' * 104}\n判据汇总\n{'=' * 104}")
    print("  说明：`cca` 只覆盖 0–11，注入层 12/18/23 的 6 次运行在其量程外；")
    print("        『字面』按预注册原文（分母 10），『量程受限』分母仅含量程内运行。")
    print("        ⚠️ 两行都是 **ZERO 口径（地板 1e-6）**，对 `clean` 是同义反复、")
    print("        只能作管线健全性对照；定位相关信息只在『匹配 H0』行（可测率）里。")
    if not uni:
        print("        ⚠️ `uniform` 参照尚未落地 ⇒ 『匹配 H0』列全部不可测，")
        print("        本节此时**只有同义反复读数**，不得引用为定位结果（见 note 18 §8.5.1d）。")
    for k in MAIN:
        h, n = p1.get(k, (0, 0))
        h2, n2 = p1r.get(k, (0, 0))
        s2 = (f"　| 量程受限 {h2}/{n2} " + ("✅" if n2 and h2 >= 0.9 * n2 else "❌")) \
            if n2 and n2 < n else ""
        print(f"  P1 [{k}] 字面 {h}/{n} "
              + ("✅" if n and h >= 0.9 * n else "❌") + s2)
        hh, nn, nd, hhi, ndi = p1h.get(k, (0, 0, 0, 0, 0))
        if nd:
            print(f"        └ 匹配 H0：可测 {nd}/{nn}，可测时命中 {hh}/{nd}"
                  + (f"；量程受限 可测 {ndi}/{n2}、命中 {hhi}/{ndi}" if ndi != nd else "")
                  + "（**这才是非平凡读数**）")
        else:
            print(f"        └ 匹配 H0：可测 0/{nn} ⇒ 无法判定（参照缺失或全部不可测）")
    print(f"  P2 阳性对照 " + ("✅" if not bad else "❌"))


if __name__ == "__main__":
    main()
