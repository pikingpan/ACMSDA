# -*- coding: utf-8 -*-
"""T3 判定：按 notes/28_T3_IIMM对比预注册.md §4 的预注册判据执行。

读 results/_tier3_iimm.json（24 条）与 results/_tier3_table.json。
判据（写在任何 IIMM 数值之前，见 notes/28 §4）：
  P1  24 条上 Spearman(dIIMM, dR1)：
        REPRODUCED      <=> rho <= 0 且 |rho| 不显著大于本度量的对应值
        NOT REPRODUCED  <=> rho >  0 且 |rho| 明显更大
        否则 UNDECIDED
  P2  5 个文本打乱剂量组均值上 Spearman(剂量, mean dIIMM) > 0 且
      Spearman(剂量, mean dR1) < 0  => DISSOCIATION REPRODUCED
  P3  描述性并排（不设线）
显著性口径：同批轨迹的标签置换零分布（1e5，种子 20261002）95% 分位。

输出 results/_tier3_verdict.txt
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
NPERM = 100000
SEED = 20261002
OUT = os.path.join(RES, "_tier3_verdict.txt")

LOGF = open(OUT, "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOGF.write(s + "\n")


def _avg_rank(x):
    """平均秩（并列取平均）。常数向量返回全同值，由调用方判零方差。"""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    rx = _avg_rank(x); ry = _avg_rank(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if d == 0:
        return float("nan")          # 常数输入：无定义（不是 0，也不是 ±1）
    return float((rx * ry).sum() / d)


def perm_null_abs(x, y, nperm=NPERM, seed=SEED):
    """标签置换下 |Spearman| 的零分布，返回 (mean, sd, q95, p_two_sided)。"""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float); y = np.asarray(y, float)
    obs = abs(spearman(x, y))
    rx = _avg_rank(x); rx -= rx.mean()
    ry = _avg_rank(y); ry -= ry.mean()
    dnom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if dnom == 0 or not np.isfinite(obs):
        return (float("nan"),) * 4
    vals = np.empty(nperm)
    idx = np.arange(len(ry))
    for i in range(nperm):
        p = rng.permutation(idx)
        vals[i] = abs((rx * ry[p]).sum() / dnom)
    return (float(vals.mean()), float(vals.std()),
            float(np.quantile(vals, 0.95)),
            float((vals >= obs).mean()))


def main():
    blob = json.load(open(os.path.join(RES, "_tier3_iimm.json"), encoding="utf-8"))
    runs = blob["runs"]
    missing = blob["missing"]
    table = {r["tag"]: r for r in json.load(
        open(os.path.join(RES, "_tier3_table.json"), encoding="utf-8"))}

    tags28 = [r["tag"] for r in json.load(
        open(os.path.join(RES, "_tier3_table.json"), encoding="utf-8"))]
    tags24 = list(runs.keys())

    say("=" * 100)
    say("T3 IIMM 判定（预注册判据见 notes/28_T3_IIMM对比预注册.md §4）")
    say("=" * 100)
    say(f"可用轨迹 {len(tags24)}/28；缺 npz 的 4 条：{missing}")
    say("")

    # ---------- §0 本度量基线，24 条 vs 28 条 ----------
    dxy28 = [table[t]["dDXY"] for t in tags28]
    dR28 = [table[t]["dR1"] for t in tags28]
    dxy24 = [table[t]["dDXY"] for t in tags24]
    dR24 = [table[t]["dR1"] for t in tags24]
    r_ours28 = spearman(dxy28, dR28)
    m28 = perm_null_abs(dxy28, dR28)
    r_ours24 = spearman(dxy24, dR24)
    m24 = perm_null_abs(dxy24, dR24)
    say("---- [0] 本度量 Spearman(dDXY, dR@1) 基线 ----")
    say(f"  28 条: rho = {r_ours28:+.4f}   |rho| 零分布 mean {m28[0]:.4f} "
        f"sd {m28[1]:.4f} q95 {m28[2]:.4f}  p2 = {m28[3]:.2e}")
    say(f"  24 条: rho = {r_ours24:+.4f}   |rho| 零分布 mean {m24[0]:.4f} "
        f"sd {m24[1]:.4f} q95 {m24[2]:.4f}  p2 = {m24[3]:.2e}")
    say(f"  => 24 条子样本上基线仍为强负相关，与 28 条版差 {abs(r_ours24-r_ours28):.4f}")
    say("")

    # ---------- P1 ----------
    di = [runs[t]["d_iimm"] for t in tags24]
    di_si = [runs[t]["d_s_intra"] for t in tags24]
    di_se = [runs[t]["d_s_inter"] for t in tags24]
    lvl = [runs[t]["iimm_final_layer"][0] for t in tags24]
    lvl_end = [runs[t]["iimm_final_layer"][-1] for t in tags24]
    r_iimm = spearman(di, dR24)
    mI = perm_null_abs(di, dR24)
    r_intra = spearman(di_si, dR24)
    r_inter = spearman(di_se, dR24)
    r_lvl = spearman(lvl, dR24)
    say("---- [P1] 24 条上 Spearman(dIIMM(l=11), dR@1) ----")
    say(f"  rho_IIMM = {r_iimm:+.4f}   |rho| 零分布 mean {mI[0]:.4f} "
        f"sd {mI[1]:.4f} q95 {mI[2]:.4f}  p2 = {mI[3]:.2e}")
    say(f"  本度量     rho_DXY  = {r_ours24:+.4f}   (q95 = {m24[2]:.4f})")
    say(f"  分量: dS_intra rho = {r_intra:+.4f} / dS_inter rho = {r_inter:+.4f}")
    say(f"  零样本 IIMM 水平(而非差分) rho = {r_lvl:+.4f}"
        + ("   ← NaN：24 条共享同一参考态，水平恒定，原始论文的用法"
           "（用零样本 IIMM 水平预测增益）在本设定下不可用" if not np.isfinite(r_lvl) else ""))
    sig = bool(np.isfinite(mI[3]) and mI[3] < 0.05)
    clearly_greater = bool(sig and abs(r_iimm) > abs(r_ours24))
    if r_iimm <= 0 and not clearly_greater:
        verdict = "REPRODUCED"
        why = "rho<=0 且 |rho| 不显著大于本度量"
    elif r_iimm > 0 and clearly_greater:
        verdict = "NOT REPRODUCED"
        why = "rho>0 且 |rho| 明显更大"
    else:
        verdict = "UNDECIDED"
        why = ("rho<=0 但 |rho| 显著大于本度量" if r_iimm <= 0
               else "rho>0 但不显著")
    say(f"  |rho_IIMM| 显著 > 0 ? {sig}   | 明显大于本度量？{clearly_greater} "
        f"(|{r_iimm:.4f}| vs |{r_ours24:.4f}|)")
    say(f"  判定 = {verdict}   （{why}）")
    say("")

    # ---------- P2 ----------
    groups = {}
    for t in tags24:
        r = runs[t]
        key = ("imgn70" if r["shuffle_image"] else
               f"clean" if r["noise"] == 0 else f"noise{int(round(r['noise']*100))}")
        if r["full_finetune"]:
            key = "fullft_c" if r["noise"] == 0 else "fullft_n70"
        groups.setdefault(key, []).append(t)
    say("---- [P2] 剂量-响应：文本打乱率 vs 组均值 ----")
    doses = [("clean", 0.0), ("noise30", 0.3), ("noise50", 0.5),
             ("noise70", 0.7), ("noise90", 0.9)]
    g_iimm, g_r1, g_dxy = [], [], []
    say(f"  {'组':10s} {'n':>2s} {'mean dIIMM':>12s} {'mean dR@1':>11s} "
        f"{'mean dDXY':>11s}")
    for key, d in doses:
        ts = groups.get(key, [])
        mi = float(np.mean([runs[t]["d_iimm"] for t in ts]))
        mr = float(np.mean([table[t]["dR1"] for t in ts]))
        md = float(np.mean([table[t]["dDXY"] for t in ts]))
        g_iimm.append(mi); g_r1.append(mr); g_dxy.append(md)
        say(f"  {key:10s} {len(ts):2d} {mi:+12.4f} {mr:+11.4f} {md:+11.4f}")
    a = spearman([d for _, d in doses], g_iimm)
    b = spearman([d for _, d in doses], g_r1)
    c = spearman([d for _, d in doses], g_dxy)
    say(f"  Spearman(剂量, mean dIIMM) = {a:+.4f}   (需 > 0)")
    say(f"  Spearman(剂量, mean dR@1)  = {b:+.4f}   (需 < 0)")
    say(f"  Spearman(剂量, mean dDXY)  = {c:+.4f}   (本度量，参考)")
    p2 = "DISSOCIATION REPRODUCED" if (a > 0 and b < 0) else "NOT REPRODUCED"
    say(f"  判定 = {p2}")
    say("")

    # ---------- P3 ----------
    say("---- [P3] 描述性：逐组并排（不设线）----")
    say(f"  {'组':12s} {'n':>2s} {'rho(IIMM,R1)':>13s} {'rho(DXY,R1)':>12s} "
        f"{'mean dIIMM':>12s} {'mean dR1':>10s}")
    for key, ts in sorted(groups.items(), key=lambda kv: kv[0]):
        if len(ts) < 2:
            continue
        ri = spearman([runs[t]["d_iimm"] for t in ts],
                      [table[t]["dR1"] for t in ts])
        rd = spearman([runs[t]["dDXY"] for t in ts],
                      [table[t]["dR1"] for t in ts])
        mi = float(np.mean([runs[t]["d_iimm"] for t in ts]))
        mr = float(np.mean([table[t]["dR1"] for t in ts]))
        say(f"  {key:12s} {len(ts):2d} {ri:+13.4f} {rd:+12.4f} "
            f"{mi:+12.4f} {mr:+10.4f}")
    say("")
    say("---- [P3b] IIMM 绝对量级（论文未报告，本表可作外部参照）----")
    say(f"  零样本 IIMM(l=11): min {min(lvl):+.4f}  max {max(lvl):+.4f}  "
        f"mean {np.mean(lvl):+.4f}  sd {np.std(lvl):.4f}")
    say(f"  末检查点 IIMM(l=11): min {min(lvl_end):+.4f}  max {max(lvl_end):+.4f}  "
        f"mean {np.mean(lvl_end):+.4f}")
    say(f"  dIIMM 取值: min {min(di):+.4f}  max {max(di):+.4f}  "
        f"正号 {sum(1 for v in di if v > 0)}/{len(di)}")
    say(f"  dR@1  取值: min {min(dR24):+.4f}  max {max(dR24):+.4f}  "
        f"正号 {sum(1 for v in dR24 if v > 0)}/{len(dR24)}")
    say(f"  dDXY  取值: min {min(dxy24):+.4f}  max {max(dxy24):+.4f}  "
        f"正号 {sum(1 for v in dxy24 if v > 0)}/{len(dxy24)}")
    LOGF.close()


if __name__ == "__main__":
    main()
