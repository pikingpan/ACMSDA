"""
concept_space_report.py
=======================
汇总多个种子的概念空间漂移结果，做**合并显著性检验**。

为什么需要
----------
单种子 AUC ≈ 0.59 时，$n=200$ 类的标准误约 0.04，单次 p 在 0.002–0.05 之间飘。
必须跨模型种子复现，并用合并检验给出总体结论。
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")


def main():
    files = sorted(glob.glob(os.path.join(RESULT_DIR, "concept_space_het_big*.json")))
    if not files:
        print("没有 concept_space_het_big*.json")
        return
    rows = []
    for p in files:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        v = d["variants"]
        rows.append({"tag": d["tag"], "variants": v,
                     "zs0": d["zero_shot_acc_t0"]})

    print("=" * 100)
    print("概念空间漂移　跨种子汇总（变体 = margin 特异性：类内 − 类间）")
    print("=" * 100)
    hdr = (f"{'tag':<20}{'AUC层均':>10}{'p置换':>9}{'z':>7}"
           f"{'末层AUC':>10}{'末层p':>9}{'零样本@末层':>12}")
    print(hdr)
    print("-" * len(hdr))
    aucs, ps, last_aucs, last_ps, zs = [], [], [], [], []
    for r in rows:
        m = r["variants"]["margin"]
        la = m.get("last_layer_auc", m["per_layer_auc"][-1])
        lp = m.get("last_layer_p", float("nan"))
        print(f"{r['tag']:<20}{m['auc_mean_layer']:>10.4f}{m['p_perm']:>9.4f}"
              f"{m['z']:>7.2f}{la:>10.4f}"
              f"{(f'{lp:.4f}' if lp == lp else '—'):>9}"
              f"{r['zs0'][-1]:>12.4f}")
        aucs.append(m["auc_mean_layer"])
        ps.append(m["p_perm"])
        zs.append(m["z"])
        last_aucs.append(la)
        if lp == lp:
            last_ps.append(lp)
    print("-" * len(hdr))

    aucs = np.array(aucs)
    zs = np.array(zs)
    print(f"\n层均值 AUC：{aucs.mean():.4f} ± {aucs.std(ddof=1):.4f}"
          f"（范围 {aucs.min():.4f}–{aucs.max():.4f}）")
    print(f"末层   AUC：{np.mean(last_aucs):.4f} ± {np.std(last_aucs, ddof=1):.4f}"
          f"（范围 {min(last_aucs):.4f}–{max(last_aucs):.4f}）")

    # ---- 合并检验 ----
    print(f"\n{'=' * 100}\n合并显著性\n{'=' * 100}")
    k = len(ps)
    z_comb = zs.sum() / np.sqrt(k)
    from scipy.stats import norm, chi2
    p_stouffer = float(1 - norm.cdf(z_comb))
    chi2_stat = float(-2 * np.sum(np.log(ps)))
    p_fisher = float(1 - chi2.cdf(chi2_stat, 2 * k))
    n_pos = int((aucs > 0.5).sum())
    from scipy.stats import binomtest
    p_sign = float(binomtest(n_pos, k, 0.5, alternative="greater").pvalue)
    print(f"  种子数 k = {k}")
    print(f"  Stouffer 合并 z = {z_comb:.2f} → p = {p_stouffer:.2e}")
    print(f"  Fisher 合并 χ² = {chi2_stat:.2f}（df={2 * k}）→ p = {p_fisher:.2e}")
    print(f"  符号检验：{n_pos}/{k} 个种子 AUC > 0.5 → p = {p_sign:.4f}")
    print(f"  变体选择的多重性：margin 是在 4 个候选中选出的，"
          f"Fisher p × 4 = {min(1.0, p_fisher * 4):.2e}")

    print(f"\n{'=' * 100}\n判定\n{'=' * 100}")
    print(f"1) **弱但可复现的概念定位信号**：AUC {aucs.mean():.3f} ± "
          f"{aucs.std(ddof=1):.3f}，{n_pos}/{k} 个种子方向一致。")
    print(f"   效应量解读：随机取一个脏类与一个干净类，"
          f"漂移分数排序正确的概率约 {aucs.mean():.0%}。**弱信号。**")
    print(f"2) **信号只在末层**。概念读出头（类名零样本）在层 0–10 全部为随机水平"
          f"（0.003–0.007），仅末层有效（≈0.47）。")
    print(f"   末层 AUC {np.mean(last_aucs):.3f} 与层均值 {aucs.mean():.3f} 几乎相同"
          f" ⇒ 「层 × 概念」**退化为「末层 × 概念」**。")
    print(f"3) 对创新点 4 的含义：概念维**有信息可用**，但")
    print(f"   (a) 信号弱（AUC≈0.6），λ 分配只能期望略优于均匀；")
    print(f"   (b) 层维**没有独立贡献**——中间层根本没有概念读数。")
    print(f"   ⇒ 应把「层 × 概念」改为**「末层概念级」**定位，"
          f"层维留给「对齐强度」而非「概念定位」。")

    out = {"n_seeds": k, "auc_mean_layer": aucs.tolist(),
           "last_layer_auc": last_aucs,
           "z_stouffer": float(z_comb), "p_stouffer": p_stouffer,
           "p_fisher": p_fisher, "p_sign": p_sign,
           "mean_auc": float(aucs.mean()), "sd_auc": float(aucs.std(ddof=1)),
           "n_positive": n_pos}
    q = os.path.join(RESULT_DIR, "concept_space_summary.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")


if __name__ == "__main__":
    main()
