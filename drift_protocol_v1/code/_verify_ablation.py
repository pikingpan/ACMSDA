"""核对 note 15 / 13 引用的 3 种子数字。"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "results", "layer_ablation_lambda01.json")
d = json.load(open(p, encoding="utf-8"))

print("seeds:", d["seeds"])
print("\n== 逐种子 ==")
for s in d["seeds"]:
    x = d["per_seed"][str(s)]
    print(f"  {s}: base={x['base']['anchor_cls']:.4f} "
          f"uniform={x['uniform']['anchor_cls']:.4f} "
          f"ueff={x['uniform_effect']['anchor_cls']:+.4f} "
          f"Σ={x['sum']['anchor_cls']:+.4f} "
          f"n_pos={x['n_pos_anchor']}/12 "
          f"beat_uni={x['n_better_than_uniform']}/12")

print(f"\n== 比值（Σ/均匀）==")
r = np.array(d["ratio_sum_over_uniform"])
print(f"  {np.round(r, 2).tolist()}  mean={r.mean():.2f} sd={r.std(ddof=1):.2f}")
print(f"  note 写 '均值 1.23 ± 2.33' -> "
      f"{'OK' if abs(r.mean() - 1.23) < 0.01 and abs(r.std(ddof=1) - 2.33) < 0.01 else 'MISMATCH'}")

print(f"\n== 门控 vs 非门控（合并）==")
mask = np.array(d["gate_mask"], bool)
gm, ng = [], []
for s in d["seeds"]:
    g = np.array(d["per_seed"][str(s)]["gains"]["anchor_cls"])
    gm += list(g[mask]); ng += list(g[~mask])
gm, ng = np.array(gm), np.array(ng)
u, pv = mannwhitneyu(gm, ng, alternative="greater")
print(f"  门控 {gm.mean():+.5f} (n={len(gm)}) vs 其余 {ng.mean():+.5f} "
      f"(n={len(ng)})  p={pv:.4f}")
print(f"  note 写 '-0.00012 vs +0.00167, p=0.97' -> "
      f"{'OK' if abs(gm.mean() + 0.00012) < 1e-5 and abs(ng.mean() - 0.00167) < 1e-5 and abs(pv - 0.9726) < 0.001 else 'MISMATCH'}")

print(f"\n== 0/N 优于均匀 ==")
tot = sum(d["per_seed"][str(s)]["n_better_than_uniform"] for s in d["seeds"])
print(f"  {tot}/{len(d['seeds']) * 12}  -> note 写 0/36 "
      f"{'OK' if tot == 0 and len(d['seeds']) * 12 == 36 else 'MISMATCH'}")

print(f"\n== 合并符号 ==")
print(f"  {d['pooled_pos_anchor']}/{d['pooled_total']} 为正, p={d['p_pooled_sign']:.4f}"
      f"  -> note 写 '24/36, p=0.0326' "
      f"{'OK' if d['pooled_pos_anchor'] == 24 and abs(d['p_pooled_sign'] - 0.0326) < 1e-3 else 'MISMATCH'}")

print(f"\n== 跨种子可复现性（重算以确认）==")
for k in ("anchor_cls", "val_cls", "anchor_r1"):
    vecs = [np.array(d["per_seed"][str(s)]["gains"][k]) for s in d["seeds"]]
    rs = [pearsonr(vecs[i], vecs[j])[0]
          for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
    print(f"  {k:<12} {np.round(rs, 3).tolist()}  均值 {np.mean(rs):+.3f}")

print(f"\n== 深浅 ==")
for name, idx in (("浅层0-5", range(0, 6)), ("深层6-11", range(6, 12))):
    m = [np.array(d["per_seed"][str(s)]["gains"]["anchor_cls"])[list(idx)].mean()
         for s in d["seeds"]]
    print(f"  {name}: {np.mean(m):+.5f}")
sh = [np.array(d["per_seed"][str(s)]["gains"]["anchor_cls"])[0:6].mean() for s in d["seeds"]]
dp = [np.array(d["per_seed"][str(s)]["gains"]["anchor_cls"])[6:12].mean() for s in d["seeds"]]
print(f"  MWU p={mannwhitneyu(dp, sh, alternative='greater').pvalue:.4f}"
      f"  -> note 写 p=0.65 "
      f"{'OK' if abs(mannwhitneyu(dp, sh, alternative='greater').pvalue - 0.65) < 0.01 else 'MISMATCH'}")

print(f"\n== 逐层 3 种子均值与同号计数（note 15 §2 表）==")
for l in range(12):
    v = np.array([d["per_seed"][str(s)]["gains"]["anchor_cls"][l]
                  for s in d["seeds"]])
    same = int((np.sign(v) == np.sign(v[0])).sum())
    star = " *" if same == 3 else ""
    print(f"  L{l:<2} {np.round(v, 4).tolist()}  mean={v.mean():+.4f} "
          f"同号={same}/3{star}")
