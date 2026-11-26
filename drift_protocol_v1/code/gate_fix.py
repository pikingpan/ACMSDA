"""
gate_fix.py
===========
浅层门控问题的**修正与收尾**。

诊断结论（`shallow_probe.py`）
------------------------------
用**在配对打乱的样本上拟合**的 CCA 映射（不含任何跨模态信息）测同一个漂移，
结果与真实映射**逐层几乎相同**（层 0–1 比值 1.00，层 3 为 0.90）。
⇒ 浅层那个 0.228 的"跨模态漂移"是**任意线性映射对微小表征变化的放大**，
不是耦合变化。**旧门控是对的，§8.9 的"耦合先坏"必须撤回。**

本脚本做三件事
--------------
1. **原理化门控**：把拍出来的"5×随机"换成配对打乱基准
   （``acc(real) − acc(null) > 3σ``，σ 为准确率的二项标准误）。
2. **门控受限的修正读数**：把所有轨迹的漂移重心在**通过门控的层**上重算，
   检验"跨模态漂移比重模态浅"这一条在门控内是否还成立、跨种子是否复现。
   注意门控掩码只依赖 t0（预训练模型 + 固定锚点集），
   因此对全部种子与条件**同一个掩码**。
3. **免门控的第二仪器**：线性 CKA（无参数、无拟合、无容量地板）。
   给出它的配对打乱零假设、随深度的形态、以及轨迹上的变化量。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driftmetrics import cka_linear  # noqa: E402

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
FEAT_DIR = os.path.join(ROOT, "data", "trajectory_feats")
RESULT_DIR = os.path.join(ROOT, "results")
SPLIT_SEED = 20260923
SEED_TAG = "clean"          # 唯一有落盘特征的轨迹（t0 与所有种子相同）


def _com(per_layer: np.ndarray, mask: np.ndarray | None = None) -> float:
    """漂移重心层（0=最浅）。uniform 基线 = (L-1)/2。"""
    v = np.asarray(per_layer, float)
    if mask is not None:
        v = np.where(mask, v, 0.0)
    L = len(v)
    s = v.sum()
    return float(np.sum(np.arange(L) * v) / s) if s > 1e-12 else float("nan")


# --------------------------------------------------------------------------
# 1. t0 上的逐层诊断 → 门控掩码 + CKA
# --------------------------------------------------------------------------


def t0_diagnostics(n_fit: int = 500, k: int = 64, ridge: float = 10.0,
                   verbose: bool = True) -> dict:
    from layer_alignment import LinearCCA
    from driftmetrics import cosine_profile
    from train_trajectory import load_step_feats

    _, raw0 = load_step_feats(FEAT_DIR, SEED_TAG, 0)
    L = len(raw0)
    n = raw0[0][0].shape[0]
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    fit, ev = np.sort(perm[:n_fit]), np.sort(perm[n_fit:])
    n_ev = len(ev)

    def _acc(aligner, Xe, Ye):
        """必须用**余弦**相似度。

        CCA 投影后各行范数不同，裸点积的 argmax 与余弦的 argmax 不等价。
        项目其余部分（``zeroshot_accuracy`` / ``self_retrieval_accuracy``）
        统一用余弦，这里必须一致，否则门控掩码会与既有读数冲突。
        """
        return float(np.mean(
            np.argmax(cosine_profile(aligner.transform(X=Xe),
                                     aligner.transform(Y=Ye)), axis=1)
            == np.arange(len(Xe))))

    rows = []
    for l in range(L):
        X0, Y0 = raw0[l]
        Xe, Ye = X0[ev], Y0[ev]
        real = LinearCCA(n_components=k, ridge=ridge, standardize=True
                         ).fit(X0[fit], Y0[fit])
        accs_null, ckas_null = [], []
        for rep in range(3):
            shuf = np.random.default_rng(100 + rep).permutation(len(Y0[fit]))
            null = LinearCCA(n_components=k, ridge=ridge, standardize=True
                             ).fit(X0[fit], Y0[fit][shuf])
            accs_null.append(_acc(null, Xe, Ye))
            p = np.random.default_rng(200 + rep).permutation(n_ev)
            ckas_null.append(cka_linear(Xe, Ye[p]))
        acc_real = _acc(real, Xe, Ye)
        rows.append({
            "layer": l, "acc_real": acc_real,
            "acc_null": float(np.mean(accs_null)),
            "acc_null_std": float(np.std(accs_null)),
            "excess_acc": acc_real - float(np.mean(accs_null)),
            "cka_t0": cka_linear(Xe, Ye),
            "cka_null": float(np.mean(ckas_null)),
            "cka_null_std": float(np.std(ckas_null)),
            # 超额典型相关（配对打乱基线），§8.4 已建立的做法
            "rho1_real": float(real.rho[0]),
        })

    sigma = np.sqrt(0.002 * (1 - 0.002) / n_ev)     # 准确率的二项标准误（近随机水平）
    A = lambda key: np.array([r[key] for r in rows])  # noqa: E731
    out = {
        "rows": rows, "n_eval": n_ev, "sigma": float(sigma),
        "thr_3sigma": float(3 * sigma),
        "gate_old": (A("acc_real") > 5.0 / n_ev).tolist(),
        "gate_principled": (A("excess_acc") > 3 * sigma).tolist(),
        "cka_null_sig": (A("cka_t0") > A("cka_null") + 3 * A("cka_null_std")).tolist(),
    }
    if verbose:
        print(f"\n{'=' * 100}")
        print(f"t0 逐层诊断（掩码只依赖 t0 ⇒ 对全部种子/条件通用）")
        print(f"{'=' * 100}")
        print(f"评估子集 n={n_ev}；准确率二项标准误 σ={sigma:.5f}；"
              f"3σ 阈值={3 * sigma:.5f}")
        hdr = (f"{'层':>3}{'acc(real)':>11}{'acc(null)':>11}{'超额acc':>10}"
               f"{'旧门控':>8}{'新门控':>8}{'CKA@t0':>10}{'CKA零假设':>11}{'CKA显著':>9}")
        print(hdr)
        print("-" * len(hdr))
        for i, r in enumerate(rows):
            print(f"{r['layer']:>3}{r['acc_real']:>11.4f}{r['acc_null']:>11.4f}"
                  f"{r['excess_acc']:>+10.4f}"
                  f"{('是' if out['gate_old'][i] else '否'):>8}"
                  f"{('是' if out['gate_principled'][i] else '否'):>8}"
                  f"{r['cka_t0']:>10.4f}{r['cka_null']:>11.4f}"
                  f"{('是' if out['cka_null_sig'][i] else '否'):>9}")
        print("-" * len(hdr))
        print(f"旧门控通过 {sum(out['gate_old'])}/{L}　"
              f"新门控通过 {sum(out['gate_principled'])}/{L}　"
              f"CKA 显著 {sum(out['cka_null_sig'])}/{L}")
        print(f"（CKA 零假设 ≈ {np.mean(A('cka_null')):.4f}，"
              f"即打乱配对后 CKA 几乎为 0 —— 它不需要门控就有内建零基线）")
    return out


# --------------------------------------------------------------------------
# 2. 门控受限的修正读数（全部轨迹）
# --------------------------------------------------------------------------


def restricted_reading(diag: dict, verbose: bool = True) -> list[dict]:
    mask_old = np.array(diag["gate_old"])
    mask_new = np.array(diag["gate_principled"])
    L = len(mask_old)
    files = sorted(p for p in glob.glob(os.path.join(RESULT_DIR,
                                                     "trajectory_*.json"))
                   if "smoke" not in p and "summary" not in p)
    out = []
    for p in files:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        t0, tN = d["trajectory"][0], d["trajectory"][-1]
        xy = np.array(tN["d_xy"])
        xx = np.array(tN["d_xx"])
        yy = np.array(tN["d_yy"])
        out.append({
            "tag": d["tag"], "noise": d["config"]["noise"], "seed": d["config"]["seed"],
            "L": L,
            "com_xy_all": _com(xy), "com_xx_all": _com(xx), "com_yy_all": _com(yy),
            "com_xy_old": _com(xy, mask_old), "com_xx_old": _com(xx, mask_old),
            "com_xy_new": _com(xy, mask_new), "com_xx_new": _com(xx, mask_new),
            "gap_all": _com(xx) - _com(xy),
            "gap_old": _com(xx, mask_old) - _com(xy, mask_old),
            "gap_new": _com(xx, mask_new) - _com(xy, mask_new),
            "dxy_end": float(tN["d_xy_mean"]),
            "dxy_gated_end": float(np.mean(xy[mask_new])),
        })
    if verbose:
        print(f"\n{'=' * 100}")
        print("门控受限的修正读数：跨模态 vs 单模态 的漂移重心差"
              "（正 = 跨模态漂移更浅）")
        print(f"{'=' * 100}")
        print(f"旧门控掩码层 {np.where(mask_old)[0].tolist()}")
        print(f"新门控掩码层 {np.where(mask_new)[0].tolist()}")
        print()
        hdr = (f"{'轨迹':<22}{'噪声':>6}{'重心差(全部)':>14}{'重心差(旧门控)':>16}"
               f"{'重心差(新门控)':>16}{'D_XY末(门控)':>14}")
        print(hdr)
        print("-" * len(hdr))
        for r in out:
            print(f"{r['tag']:<22}{r['noise']:>6.0%}{r['gap_all']:>14.2f}"
                  f"{r['gap_old']:>16.2f}{r['gap_new']:>16.2f}"
                  f"{r['dxy_gated_end']:>14.4f}")
        print("-" * len(hdr))

        from scipy import stats as st
        for key, lab in (("gap_all", "全部层"), ("gap_old", "旧门控层"),
                         ("gap_new", "新门控层")):
            g = {}
            for r in out:
                g.setdefault(r["noise"], []).append(r[key])
            ks = sorted(g)
            if len(ks) < 2:
                continue
            a, b = np.array(g[ks[0]]), np.array(g[ks[1]])
            print(f"\n  [{lab}] 噪声 {ks[0]:.0%} 均值 {a.mean():+.2f}±{a.std(ddof=1):.2f}"
                  f"　噪声 {ks[1]:.0%} 均值 {b.mean():+.2f}±{b.std(ddof=1):.2f}")
            if len(a) == len(b):
                t, pv = st.ttest_rel(b, a)
                print(f"           每个轨迹的重心差都为正："
                      f"{bool((np.concatenate([a, b]) > 0).all())}"
                      f"　跨条件配对 t={t:.2f}, p={pv:.3f}")
    return out


def replication(rows: list[dict], verbose: bool = True) -> dict:
    """跨种子复现检验：门控受限后重心差是否仍一致为正。"""
    from scipy import stats as st
    res = {}
    if verbose:
        print(f"\n{'=' * 100}\n跨种子复现（门控受限）\n{'=' * 100}")
    for key, lab in (("gap_all", "全部层"), ("gap_old", "旧门控"), ("gap_new", "新门控")):
        g = {}
        for r in rows:
            g.setdefault(r["noise"], []).append(r[key])
        ks = sorted(g)
        a, b = np.array(g[ks[0]]), np.array(g[ks[1]])
        d = b - a
        t, pv = st.ttest_rel(b, a) if len(a) == len(b) else (np.nan, np.nan)
        signs = "".join("+" if v > 0 else "-" for v in np.concatenate([a, b]))
        res[key] = {"clean_mean": float(a.mean()), "clean_sd": float(a.std(ddof=1)),
                    "noise_mean": float(b.mean()), "noise_sd": float(b.std(ddof=1)),
                    "all_positive": bool((np.concatenate([a, b]) > 0).all()),
                    "paired_t": float(t), "paired_p": float(pv), "signs": signs}
        if verbose:
            print(f"  [{lab:<8}] clean {a.mean():+.2f}±{a.std(ddof=1):.2f}　"
                  f"noise {b.mean():+.2f}±{b.std(ddof=1):.2f}　"
                  f"配对策 p={pv:.3f}　"
                  f"{'✅ 全部为正' if res[key]['all_positive'] else '⚠ 有非正值'}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fit", type=int, default=500)
    a = ap.parse_args()

    if not os.path.exists(os.path.join(FEAT_DIR, f"{SEED_TAG}_step00000.npz")):
        print(f"缺少 {SEED_TAG} 的 t0 特征。先用 train_trajectory.py 跑一次"
              f"（默认会落盘）。")
        sys.exit(1)

    diag = t0_diagnostics(n_fit=a.n_fit)
    rows = restricted_reading(diag)
    rep = replication(rows)

    p = os.path.join(RESULT_DIR, "gate_fix.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"t0_diagnostics": diag, "restricted": rows,
                   "replication": rep}, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {p}")
