"""
layer_ablation_report.py
========================
λ=0.1 下的**单层消融**（多种子版）：哪些层的对齐是有益的？

为什么这是"测量-干预鸿沟"一节的主要证据
----------------------------------------
它同时给出四种死因里的三种，且每一种都是可证伪的定量主张：

* **不可分**：单层效应之和 ≫ 均匀效应（次可加）⇒ 对齐压力是跨层累积的，
  不存在"逐层预算"这个被分配的客体；
* **无信号**：CCA 有效性门控不能预测哪些层受益 ⇒ 没有可用来分配的定位量；
* **不可赢**：没有单层能超过均匀 ⇒ 任何"选层"策略都劣于最朴素的基线。

种子与配对
----------
* 每个种子内，baseline / uniform / 12 个单层共 14 次运行**同一 seed**：
  同一 LoRA 初始化 + 同一数据顺序 + 同一噪声注入序列，只有损失项不同。
* 跨种子只做**同种子内**的比值与符号，再对种子做一致性计数（不用绝对值平均）。
* 配置文件必须锁死：condition / epochs / n_anchor / n_train / noise_mean /
  amplitude / scheme / value；并按 (kind, seed, layer) 检查键唯一。
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")

N_ANCHOR, EPOCHS, N_TRAIN, NOISE = 5640, 6, 2400, 0.4
LAMBDA = 0.1
L = 12

METRICS = [
    ("anchor_cls", "锚点 类准确率", lambda m: m["anchor_bench"]["class_acc"]),
    ("val_cls", "验证 cls_acc", lambda m: m["val"]["cls_acc"]),
    ("anchor_r1", "锚点 i2t R@1", lambda m: m["anchor_bench"]["i2t_R@1"]),
]


def load_cells():
    """→ {(kind, seed) 或 (kind, seed, layer): cell}"""
    out, seen = {}, {}
    for p in glob.glob(os.path.join(RESULT_DIR, "m1_het_*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        if not (d.get("condition") == "HET" and d.get("epochs") == EPOCHS
                and d.get("n_anchor") == N_ANCHOR
                and d.get("n_train") == N_TRAIN
                and abs(d.get("noise_mean", -1) - NOISE) < 1e-9
                and d.get("amplitude", 0.0) == 0.0):
            continue
        seed = int(d.get("seed", -1))
        if d["scheme"] == "G" and d["value"] == 0.0:
            key = ("base", seed)
        elif d["scheme"] == "G" and abs(d["value"] - LAMBDA) < 1e-9:
            key = ("uniform", seed)
        elif d["scheme"] == "ONE" and abs(d["value"] - LAMBDA) < 1e-9:
            key = ("one", seed, int(d["one_layer"]))
        else:
            continue
        if key in seen:
            raise SystemExit(f"配置冲突 {key}：{seen[key]} 与 {d['tag']}")
        seen[key] = d["tag"]
        out[key] = d
    return out


def main():
    c = load_cells()
    seeds = sorted({k[1] for k in c if k[0] == "base"})
    full = [s for s in seeds
            if ("uniform", s) in c
            and all(("one", s, l) in c for l in range(L))]
    print("=" * 104)
    print(f"λ={LAMBDA} 单层消融　种子：完整三元组 {len(full)} 个 {full}")
    if len(full) < len(seeds):
        part = [(s, sum(("one", s, l) in c for l in range(L)))
                for s in seeds if s not in full]
        print(f"  尚未完整：{part}")
    if not full:
        print("没有完整种子，先等跑完。")
        return

    fa, fv, fr = METRICS[0][2], METRICS[1][2], METRICS[2][2]

    # ---- 逐种子 ----
    per = {}
    for s in full:
        b, u = c[("base", s)], c[("uniform", s)]
        g = {k: np.array([fn(c[("one", s, l)]) - fn(b)
                          for l in range(L)]) for k, _, fn in METRICS}
        per[s] = {
            "base": {k: float(fn(b)) for k, _, fn in METRICS},
            "uniform": {k: float(fn(u)) for k, _, fn in METRICS},
            "gains": g,
            "sum": {k: float(g[k].sum()) for k, _, _ in METRICS},
            "ueff": {k: float(fn(u) - fn(b)) for k, _, fn in METRICS},
            "n_pos_anchor": int((g["anchor_cls"] > 0).sum()),
            "n_better_than_uniform":
                int(sum(fa(c[("one", s, l)]) > fa(u) for l in range(L))),
        }

    print(f"\n[1] 逐种子的逐层效应（锚点类准确率，Δ vs 同种子 λ=0）")
    hdr = f"  {'seed':>10}{'基线':>9}{'均匀':>9}" + "".join(
        f"{l:>8}" for l in range(L)) + f"{'Σ单层':>9}{'Σ/均匀':>9}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for s in full:
        p = per[s]
        row = (f"  {s:>10}{p['base']['anchor_cls']:>9.4f}"
               f"{p['uniform']['anchor_cls']:>9.4f}")
        row += "".join(f"{p['gains']['anchor_cls'][l]:>+8.4f}"
                       for l in range(L))
        ratio = (p["sum"]["anchor_cls"] / p["ueff"]["anchor_cls"]
                 if abs(p["ueff"]["anchor_cls"]) > 1e-9 else float("nan"))
        row += f"{p['sum']['anchor_cls']:>+9.4f}{ratio:>9.2f}"
        print(row)

    # ---- 汇总 ----
    print(f"\n{'=' * 104}\n[2] 结构性结论（跨 {len(full)} 个种子的一致性计数）\n{'=' * 104}")

    # (A) 不可分：Σ单层 / 均匀
    print(f"\n  (A) **不可分**：Σ单层 vs 均匀")
    ratios = []
    for s in full:
        p = per[s]
        r = (p["sum"]["anchor_cls"] / p["ueff"]["anchor_cls"]
             if abs(p["ueff"]["anchor_cls"]) > 1e-9 else float("nan"))
        ratios.append(r)
        print(f"      {s}: Σ={p['sum']['anchor_cls']:+.4f}  "
              f"均匀={p['ueff']['anchor_cls']:+.4f}  比值 {r:+.2f}")
    ratios = np.array(ratios)
    n_super = int((ratios > 1).sum())
    print(f"      ⇒ 比值 {np.nanmean(ratios):.2f} ± {np.nanstd(ratios, ddof=1):.2f}"
          f"；{n_super}/{len(full)} 个种子 Σ > 均匀（次可加）")

    # 验证准确率上的符号反转
    print(f"\n  (B) **符号反转**（验证 cls_acc）：单独压任意层 vs 全部一起压")
    n_rev = 0
    for s in full:
        p = per[s]
        n_nonneg = int((p["gains"]["val_cls"] >= 0).sum())
        ok = p["sum"]["val_cls"] > 0 and p["ueff"]["val_cls"] < 0
        n_rev += int(ok)
        print(f"      {s}: Σ={p['sum']['val_cls']:+.4f}（{n_nonneg}/{L} 层非负）"
              f"  均匀={p['ueff']['val_cls']:+.4f}"
              f"  ⇒ {'符号反转' if ok else '**未复现**'}")
    all_nonneg = sum(int((per[s]["gains"]["val_cls"] >= 0).sum())
                     for s in full)
    print(f"      ⇒ 合并 {all_nonneg}/{len(full) * L} 个单层非负；"
          f"{n_rev}/{len(full)} 个种子出现符号反转")

    # (C) 无信号：门控 vs 非门控
    dj = os.path.join(RESULT_DIR, "concept_drift_het_big.json")
    from scipy.stats import mannwhitneyu, binomtest
    mask = None
    if os.path.exists(dj):
        with open(dj, encoding="utf-8") as f:
            mask = np.array(json.load(f)["gate"]["mask"], bool)
        print(f"\n  (C) **无信号**：门控 {list(np.where(mask)[0])} vs 其余")
        gm, ngm = [], []
        for s in full:
            g = per[s]["gains"]["anchor_cls"]
            gm += list(g[mask])
            ngm += list(g[~mask])
            print(f"      {s}: 门控层均值 {g[mask].mean():+.5f}  "
                  f"其余 {g[~mask].mean():+.5f}")
        gm, ngm = np.array(gm), np.array(ngm)
        u, p = mannwhitneyu(gm, ngm, alternative="greater")
        print(f"      ⇒ 合并 门控均值 {gm.mean():+.5f}（n={len(gm)}） vs "
              f"其余 {ngm.mean():+.5f}（n={len(ngm)}）  "
              f"Mann-Whitney p={p:.4f}")
        print(f"        （**注意**：同一 seed 内 12 个层不独立，p 偏乐观）")
        n_beat = sum(per[s]["n_better_than_uniform"] for s in full)
        print(f"      最大的层效应："
              f"{[int(np.argmax(per[s]['gains']['anchor_cls'])) for s in full]}"
              f"（门控排除的层 = {sorted(set(range(L)) - set(np.where(mask)[0]))}）")

    # (D) 不可赢：0/N 优于均匀
    print(f"\n  (D) **不可赢**：单层优于均匀的个数")
    tot = 0
    for s in full:
        nb = per[s]["n_better_than_uniform"]
        tot += nb
        print(f"      {s}: {nb}/{L}")
    print(f"      ⇒ 合并 {tot}/{len(full) * L}")

    # (E) 逐层符号
    print(f"\n  (E) 单层效应为正的层数（锚点类准确率）")
    tot_pos = 0
    for s in full:
        npos = per[s]["n_pos_anchor"]
        tot_pos += npos
        p_sign = binomtest(npos, L, 0.5, alternative="greater").pvalue
        print(f"      {s}: {npos}/{L}  （单种子符号检验 p={p_sign:.4f}）")
    p_pool = binomtest(tot_pos, len(full) * L, 0.5,
                       alternative="greater").pvalue
    print(f"      ⇒ 合并 {tot_pos}/{len(full) * L} 为正，p={p_pool:.4f}")

    # (F) 深浅
    shallow, deep = np.arange(0, 6), np.arange(6, 12)
    dm, sm = [], []
    for s in full:
        g = per[s]["gains"]["anchor_cls"]
        dm.append(g[deep].mean())
        sm.append(g[shallow].mean())
    u, p = mannwhitneyu(dm, sm, alternative="greater")
    print(f"\n  (F) 深浅差异：深层 {np.mean(dm):+.5f} vs 浅层 "
          f"{np.mean(sm):+.5f}  p={p:.4f}（n={len(full)} 每侧）")

    # (G) 逐层增益在种子间是否可复现 —— 直接检验"哪一层更好"有无稳定答案
    print(f"\n{'=' * 104}\n[3] 逐层增益的跨种子可复现性（(G) 有无稳定答案）\n{'=' * 104}")
    from scipy.stats import pearsonr, spearmanr
    rep = {}
    if len(full) >= 2:
        for k, name, _ in METRICS:
            print(f"\n  {name}：种子两两之间 12 维增益向量的相关")
            rs = []
            for i in range(len(full)):
                for j in range(i + 1, len(full)):
                    a = per[full[i]]["gains"][k]
                    b = per[full[j]]["gains"][k]
                    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
                        continue
                    rp = pearsonr(a, b)[0]
                    rs_ = spearmanr(a, b)[0]
                    rs.append(rp)
                    print(f"    {full[i]} vs {full[j]}: "
                          f"Pearson {rp:+.3f}  Spearman {rs_:+.3f}")
            rep[k] = {"pearson": float(np.mean(rs)) if rs else float("nan"),
                      "n_pairs": len(rs)}
            print(f"    ⇒ 平均 Pearson {rep[k]['pearson']:+.3f}")
        print("\n  读法：相关 ≈ 0 ⇒ **逐层效应不可复现**，"
              "\"哪一层更好\"没有稳定答案")
        print("       （这直接支持死因②：没有可用来分配的信号）")
        print("        相关显著为负 ⇒ 更糟：层效应在种子间**反转**。")
    else:
        print("  需要 ≥2 个种子。")

    out = {"lam": LAMBDA, "seeds": full,
           "per_seed": {str(s): {
               "base": per[s]["base"], "uniform": per[s]["uniform"],
               "gains": {k: per[s]["gains"][k].tolist()
                         for k, _, _ in METRICS},
               "sum": per[s]["sum"], "uniform_effect": per[s]["ueff"],
               "n_pos_anchor": per[s]["n_pos_anchor"],
               "n_better_than_uniform":
                   per[s]["n_better_than_uniform"]} for s in full},
           "ratio_sum_over_uniform": ratios.tolist(),
           "n_seeds_superadditive": n_super,
           "n_seeds_sign_reversal_val": n_rev,
           "pooled_pos_anchor": tot_pos, "pooled_total": len(full) * L,
           "p_pooled_sign": float(p_pool),
           "pooled_better_than_uniform": tot,
           "cross_seed_reproducibility": rep,
           "gate_mask": (mask.astype(int).tolist() if mask is not None
                         else None)}
    q = os.path.join(RESULT_DIR, "layer_ablation_lambda01.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")


if __name__ == "__main__":
    main()
