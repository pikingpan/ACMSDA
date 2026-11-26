"""
concept_drift.py
================
EXP-M1 的**前提验证**：测出的逐 (层, 概念) 漂移矩阵能否支撑 $\lambda_{l,c}=\mu_l+\nu_c$？

要回答三件事
------------
D1 **加性结构**：$\mathcal D_{l,c}$ 是否近似 $\mu_l+\nu_c$？
    - 双向均值拟合（无交互的 two-way ANOVA）的 $R^2$
    - SVD 第一奇异值占的方差比
    若加性结构不成立，低秩 $\lambda$ 这个建模选择就没有依据，
    EXP-M1 得改用满矩阵（$L\times C$ 参数）或乘性形式。

D2 **可辨识性**：漂移能否**无标签地**找出被注入污染的类？
    这是方法能否成立的硬前提——若 $\nu_c$ 分不出脏类与干净类，
    "漂移驱动的局部 $\lambda$" 就没有任何信息可用，LC 不可能赢 G。
    用 AUC（脏类 vs 干净类）与最佳阈值准确率衡量。

D3 **层间结构**：$\mu_l$ 的形态（是否与既有结论一致：浅层大、深层小）。

用法
----
    python concept_drift.py --tag het_pilot --condition HET
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driftmetrics import cosine_profile, rank_normalize  # noqa: E402

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
ANCHOR_DIR = os.path.join(ROOT, "data", "anchor_cub2000")
FEAT_DIR = os.path.join(ROOT, "data", "expm1_feats")
RESULT_DIR = os.path.join(ROOT, "results")
ANCHOR_NAME = "cub-test-2000"


def t0_anchor_features(anchor_dir: str, force: bool = False, verbose: bool = True):
    """预训练模型上的锚点逐层特征（raw 读出）。按锚点内容哈希缓存。"""
    import cub_data

    name = cub_data.find_manifest(anchor_dir)
    with open(os.path.join(anchor_dir, f"{name}.json"), encoding="utf-8") as f:
        import json as _json
        ah = _json.load(f)["content_hash"][:12]
    p = os.path.join(FEAT_DIR, f"t0_anchor_{ah}.npz")
    if os.path.exists(p) and not force:
        z = np.load(p)
        return z["vis"], z["txt"], z["labels"]
    import open_clip
    import torch
    from layerwise_drift import CLIPExtractor, ensure_hf_endpoint
    from exp_m1 import MODEL_NAME, PRETRAINED, pooled_layers

    ensure_hf_endpoint(verbose=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    imgs, txts, labs, _, _ = cub_data.load(anchor_dir, name)
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    ex = CLIPExtractor(model_name=MODEL_NAME, readout="raw", pool="token",
                       model=model, preprocess=preprocess,
                       tokenizer=tokenizer, device=device, verbose=False)
    if verbose:
        print(f"[t0] 编码 {len(imgs)} 个锚点（预训练模型，hash {ah}）…")
    with torch.no_grad():
        V, T = pooled_layers(ex, model, preprocess, tokenizer, imgs, txts, device)
    ex.close()
    os.makedirs(FEAT_DIR, exist_ok=True)
    np.savez_compressed(p, vis=V, txt=T, labels=np.array(labs))
    if verbose:
        print(f"[t0] vis{V.shape} → {p}")
    return V, T, np.array(labs)


def fit_aligners(V0, T0, n_fit: int = 1000, k: int = 64, ridge: float = 10.0,
                 verbose: bool = True):
    """在 $t_0$ 的拟合子集上为每层拟合 CCA 基，之后冻结。

    视觉层 768 维、文本层 512 维，**不投到共享空间就没有跨模态剖面**。
    基只在 $t_0$ 上估计一次，与主协议一致。
    """
    from layer_alignment import LinearCCA

    L = V0.shape[1]
    n = V0.shape[0]
    rng = np.random.default_rng(20261003)
    perm = rng.permutation(n)
    fit, ev = np.sort(perm[:n_fit]), np.sort(perm[n_fit:])
    al = {}
    for l in range(L):
        al[l] = LinearCCA(n_components=k, ridge=ridge, standardize=True
                          ).fit(V0[fit, l, :], T0[fit, l, :])
    if verbose:
        print(f"[cca] 在 t0 的 {len(fit)} 个样本上拟合 {L} 层共享基"
              f"（k={k}, ridge={ridge}），评估用 {len(ev)} 个")
    return al, fit, ev


def drift_matrix(V0, T0, Vt, Tt, labels, n_classes: int, aligners,
                 verbose: bool = True):
    """返回 ``D[l, c]``：类 c 的锚点在层 l 上的**跨模态剖面漂移**。

    先过 $t_0$ 冻结的 CCA 基投到共享空间，再做秩归一化的 L1 差，
    然后对类 c 的图像行求均值（列遍历全部锚点）。
    """
    L = V0.shape[1]
    D = np.zeros((L, n_classes), dtype=np.float64)
    for l in range(L):
        a = aligners[l]
        C0 = rank_normalize(cosine_profile(a.transform(X=V0[:, l, :]),
                                           a.transform(Y=T0[:, l, :])))
        Ct = rank_normalize(cosine_profile(a.transform(X=Vt[:, l, :]),
                                           a.transform(Y=Tt[:, l, :])))
        row = np.abs(C0 - Ct).mean(axis=1)        # 每个图像锚点的平均漂移
        for c in range(n_classes):
            m = labels == c
            if m.any():
                D[l, c] = row[m].mean()
    if verbose:
        print(f"漂移矩阵 D {D.shape}：min={D.min():.5f} max={D.max():.5f} "
              f"mean={D.mean():.5f}")
    return D


def additive_fit(D: np.ndarray) -> dict:
    """无交互双向均值拟合 D[l,c] ≈ g + mu_l + nu_c，返回各项与 $R^2$。"""
    g = D.mean()
    mu = D.mean(axis=1) - g
    nu = D.mean(axis=0) - g
    fit = g + mu[:, None] + nu[None, :]
    ss_res = float(((D - fit) ** 2).sum())
    ss_tot = float(((D - g) ** 2).sum())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    # SVD：第一奇异值占的方差比（衡量有效秩）
    U, S, Vt = np.linalg.svd(D - g, full_matrices=False)
    var = S**2
    return {"grand": float(g), "mu": mu.tolist(), "nu": nu.tolist(),
            "r2_additive": float(r2),
            "sv_frac": [float(v / var.sum()) for v in var[:5]],
            "effective_rank": float(np.exp(
                -(lambda p: (p * np.log(p + 1e-12)).sum())(
                    var / var.sum()))),
            "resid_std": float(np.sqrt(ss_res / D.size))}


def within_concept_drift(V0, T0, Vt, Tt, labels, n_classes, aligners,
                         verbose: bool = True) -> dict:
    """**类内**耦合漂移的三种变体，检验哪一种能定位到概念。

    动机：``drift_matrix`` 对每个类 c 求的是"类 c 的图像对**全部** 2000 条文本
    的剖面变化"的均值。全局变化会淹没类内耦合的破坏，
    实测该量对污染类的 AUC 只有 0.53（≈随机）。
    要定位到概念，必须只看**类内**那一块。

    三个变体（都用 $t_0$ 冻结的 CCA 基投影后的剖面）：
    * ``within``   ：类内 10×10 子矩阵的平均余弦的变化
    * ``spec``     ：类内相似度 − 类间相似度（"特异性"）的变化
    * ``withinL1`` ：类内子矩阵秩归一化后的 L1 变化
    """
    L = V0.shape[1]
    n = V0.shape[0]
    W = np.zeros((L, n_classes))
    SP = np.zeros((L, n_classes))
    WL = np.zeros((L, n_classes))
    for l in range(L):
        a = aligners[l]
        C0 = cosine_profile(a.transform(X=V0[:, l, :]), a.transform(Y=T0[:, l, :]))
        Ct = cosine_profile(a.transform(X=Vt[:, l, :]), a.transform(Y=Tt[:, l, :]))
        R0 = rank_normalize(C0)
        Rt = rank_normalize(Ct)
        for c in range(n_classes):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            gi = np.ix_(idx, idx)
            w0, wt = C0[gi].mean(), Ct[gi].mean()
            # 类间：该子矩阵之外的行/列
            allidx = np.arange(n)
            out = np.setdiff1d(allidx, idx, assume_unique=False)
            cro = C0[np.ix_(idx, out)].mean()
            crt = Ct[np.ix_(idx, out)].mean()
            W[l, c] = w0 - wt                       # 类内耦合掉了多少
            SP[l, c] = (w0 - cro) - (wt - crt)      # 特异性掉了多少
            subs = np.ix_(idx, idx)
            WL[l, c] = np.abs(rank_normalize(C0[subs])
                              - rank_normalize(Ct[subs])).mean()
    if verbose:
        print(f"\n[D4] 类内耦合漂移三变体（形状 {W.shape}）：")
        print(f"     within   : mean={W.mean():.5f} std={W.std():.5f}")
        print(f"     spec     : mean={SP.mean():.5f} std={SP.std():.5f}")
        print(f"     withinL1 : mean={WL.mean():.5f} std={WL.std():.5f}")
    return {"within": W, "spec": SP, "withinL1": WL}


def discriminability(d_concept: np.ndarray, dirty: set[int]) -> dict:
    """用逐概念漂移区分脏类/干净类的能力。"""
    y = np.array([1 if c in dirty else 0 for c in range(len(d_concept))])
    s = np.asarray(d_concept, float)
    # AUC（Mann-Whitney U）
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return {"auc": float("nan")}
    auc = float((pos[:, None] > neg[None, :]).mean()
                + 0.5 * (pos[:, None] == neg[None, :]).mean())
    # 最佳阈值准确率
    order = np.argsort(-s)
    best_acc, best_k = 0.0, 0
    for k in range(len(s) + 1):
        pred = np.zeros(len(s), int)
        pred[order[:k]] = 1
        acc = float((pred == y).mean())
        if acc > best_acc:
            best_acc, best_k = acc, k
    # 秩和检验（正态近似）
    n1, n2 = len(pos), len(neg)
    ranks = np.argsort(np.argsort(s)) + 1
    R1 = ranks[y == 1].sum()
    U = R1 - n1 * (n1 + 1) / 2
    mu_u, sd_u = n1 * n2 / 2, np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z = (U - mu_u) / max(sd_u, 1e-12)
    return {"auc": auc, "best_acc": best_acc, "best_k": best_k,
            "n_dirty": int(n1), "n_clean": int(n2),
            "dirty_mean": float(pos.mean()), "clean_mean": float(neg.mean()),
            "z": float(z)}


def compute_gate(V0, T0, labels, aligners=None, n_fit: int = 1000, k: int = 64,
                 ridge: float = 10.0, n_rep: int = 3, verbose: bool = True):
    """在 $t_0$ 上算逐层 CCA 对齐的**原理化门控**。

    为什么必须门控：浅层的"跨模态剖面漂移"已由空映射对照证明是容量假象
    （`shallow_probe.py`）。若把逐层漂移直接当作 $\lambda$ 的分配依据，
    会把对齐权重压到浅层——那里两塔本来就没有可对齐的结构，
    压上去只会伤害模型。

    门控量：``excess = acc(真实映射) − acc(配对打乱映射)``，阈值 $3\sigma$。
    """
    from driftmetrics import cosine_profile
    from layer_alignment import LinearCCA

    L = V0.shape[1]
    n = V0.shape[0]
    rng = np.random.default_rng(20261003)
    perm = rng.permutation(n)
    fit, ev = np.sort(perm[:n_fit]), np.sort(perm[n_fit:])

    def _acc(al, Xe, Ye):
        return float(np.mean(
            np.argmax(cosine_profile(al.transform(X=Xe), al.transform(Y=Ye)),
                      axis=1) == np.arange(len(Xe))))

    rows = []
    for l in range(L):
        X, Y = V0[:, l, :], T0[:, l, :]
        real = aligners[l] if aligners is not None else LinearCCA(
            n_components=k, ridge=ridge, standardize=True).fit(X[fit], Y[fit])
        a_real = _acc(real, X[ev], Y[ev])
        nulls = []
        for rep in range(n_rep):
            sh = np.random.default_rng(500 + rep).permutation(len(Y[fit]))
            nl = LinearCCA(n_components=k, ridge=ridge, standardize=True
                           ).fit(X[fit], Y[fit][sh])
            nulls.append(_acc(nl, X[ev], Y[ev]))
        a_null = float(np.mean(nulls))
        rows.append({"layer": l, "acc_real": a_real, "acc_null": a_null,
                     "excess": a_real - a_null})
    n_ev = len(ev)
    sigma = float(np.sqrt(0.002 * 0.998 / n_ev))
    mask = [r["excess"] > 3 * sigma for r in rows]
    if verbose:
        print(f"\n[D0] 逐层门控（n_eval={n_ev}, 3σ={3 * sigma:.5f}）：")
        print("     层  " + " ".join(f"{r['layer']:>7}" for r in rows))
        print("     acc " + " ".join(f"{r['acc_real']:>7.4f}" for r in rows))
        print("     打乱 " + " ".join(f"{r['acc_null']:>7.4f}" for r in rows))
        print("     门控 " + " ".join(f"{('是' if m else '否'):>7}"
                                      for m in mask))
        print(f"     通过 {sum(mask)}/{L} 层："
              f"{[r['layer'] for r, m in zip(rows, mask) if m]}")
    return {"rows": rows, "mask": mask, "sigma": sigma,
            "threshold": 3 * sigma, "n_eval": n_ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="het_pilot")
    ap.add_argument("--condition", default="HET", choices=["HET", "HOM", "NONE"])
    ap.add_argument("--anchor-dir", default=ANCHOR_DIR)
    ap.add_argument("--feat-dir", default=FEAT_DIR)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-fit", type=int, default=1000,
                    help="门控用的 CCA 拟合样本数")
    ap.add_argument("--no-gate", action="store_true")
    a = ap.parse_args()

    import cub_data

    V0, T0, labs = t0_anchor_features(a.anchor_dir)
    p = os.path.join(a.feat_dir, f"{a.tag}_anchor.npz")
    if not os.path.exists(p):
        raise SystemExit(f"找不到 {p}；先用 exp_m1.py 跑一次带锚点落盘的运行")
    z = np.load(p)
    Vt, Tt, labs_t = z["vis"], z["txt"], z["labels"]
    if not np.array_equal(labs, labs_t):
        raise SystemExit("锚点标签与 t0 不一致，锚点集可能变了")
    n_classes = int(labs.max()) + 1

    print("=" * 96)
    print(f"逐 (层, 概念) 漂移分析　tag={a.tag}　条件={a.condition}")
    print("=" * 96)
    aligners, fit_idx, ev_idx = fit_aligners(V0, T0, n_fit=a.n_fit)
    D = drift_matrix(V0, T0, Vt, Tt, labs, n_classes, aligners)
    fit = additive_fit(D)

    from exp_m1 import dirty_classes
    dirty = set(dirty_classes(a.condition, n_classes))
    disc = discriminability(np.array(fit["nu"]) + fit["grand"], dirty)

    mu = np.array(fit["mu"])
    print(f"\nD1 加性结构：$R^2$(μ_l+ν_c) = {fit['r2_additive']:.4f}；"
          f"第一奇异值占方差 {fit['sv_frac'][0]:.3f}，前 5 个 "
          f"{[round(v, 3) for v in fit['sv_frac']]}；"
          f"有效秩 {fit['effective_rank']:.2f}；残差 std {fit['resid_std']:.5f}")
    print(f"    判定：{'加性结构成立（低秩 λ 有依据）' if fit['r2_additive'] > 0.7 else '**加性结构不足，低秩 λ 无依据**'}")

    print(f"\nD2 可辨识性（脏类 {disc['n_dirty']} vs 干净 {disc['n_clean']}）：")
    print(f"    AUC = {disc['auc']:.4f}；最佳阈值准确率 = {disc['best_acc']:.4f}"
          f"（取前 {disc['best_k']} 个）")
    print(f"    脏类平均漂移 {disc['dirty_mean']:.5f} vs 干净 "
          f"{disc['clean_mean']:.5f}；秩和 z = {disc['z']:.2f}")
    print(f"    判定：{'漂移可无标签识别污染类' if disc['auc'] > 0.75 else '**漂移识别不了污染类，LC 无信息可用**'}")

    print(f"\nD3 逐层漂移 μ_l（去均值后的层效应，均值为 0）：")
    print("    层  " + " ".join(f"{l:>8}" for l in range(len(mu))))
    print("    μ   " + " ".join(f"{v:>8.4f}" for v in mu))
    print(f"    （最大层效应在层 {int(np.argmax(mu))}，最小在层 "
          f"{int(np.argmin(mu))}）")

    # ---- D4：类内耦合漂移能否定位到概念 ----
    wc = within_concept_drift(V0, T0, Vt, Tt, labs, n_classes, aligners)
    print(f"\n{'=' * 96}\n"
          f"D4 类内变体的概念可辨识性（脏类 vs 干净类，逐层平均后成逐概念分数）\n"
          f"{'=' * 96}")
    print(f"{'变体':<12}{'AUC':>9}{'最佳acc':>10}{'脏类均值':>11}{'干净均值':>11}"
          f"{'z':>8}")
    print("-" * 62)
    d4 = {}
    for k, M in wc.items():
        s = M.mean(axis=0)
        d = discriminability(s, dirty)
        d4[k] = {"auc": d["auc"], "best_acc": d["best_acc"],
                 "dirty_mean": d["dirty_mean"], "clean_mean": d["clean_mean"],
                 "z": d["z"], "scores": s.tolist()}
        print(f"{k:<12}{d['auc']:>9.4f}{d['best_acc']:>10.4f}"
              f"{d['dirty_mean']:>11.5f}{d['clean_mean']:>11.5f}{d['z']:>8.2f}")
    print("-" * 62)
    best_k = max(d4, key=lambda k: d4[k]["auc"])
    print(f"最好变体 = {best_k}（AUC {d4[best_k]['auc']:.4f}）")
    if d4[best_k]["auc"] > 0.7:
        print("⇒ **类内变体能定位到概念**：逐概念 λ 有信息可用，EXP-M1 可继续。")
    else:
        print("⇒ 类内变体也定位不到概念。**逐概念漂移在当前构造下无信号**，")
        print("   LC 方案不可能优于 G。这是 EXP-M1 的**前提否证**——")
        print("   应如实报告，而不是继续跑一个注定无差别的对比。")

    out = {
        "tag": a.tag, "condition": a.condition, "n_classes": n_classes,
        "D_mean": float(D.mean()), "D_min": float(D.min()), "D_max": float(D.max()),
        "additive": fit, "discriminability": disc,
        "within_concept": d4,
        "d_layer": mu.tolist(),
        "d_concept_class": (np.array(fit["nu"]) + fit["grand"]).tolist(),
        "dirty_classes": sorted(dirty),
    }

    # ---- 门控：逐层漂移是否可信 ----
    if not a.no_gate:
        gate = compute_gate(V0, T0, labs, aligners=aligners, n_fit=a.n_fit)
        out["gate"] = gate
        mask = np.array(gate["mask"], bool)
        # 门控受限版：把不可信层的漂移置零
        out["d_layer_gated"] = (mu * mask).tolist()
        # 逐概念漂移：只在可信层上重算（避免被浅层假象污染）
        d_concept_gated = D[mask].mean(axis=0) if mask.any() else D.mean(axis=0)
        out["d_concept_class_gated"] = d_concept_gated.tolist()
        disc_g = discriminability(d_concept_gated, dirty)
        out["discriminability_gated"] = disc_g
        print(f"\nD2b 门控受限后的可辨识性：AUC = {disc_g['auc']:.4f}"
              f"（未门控 {disc['auc']:.4f}）；"
              f"脏类 {disc_g['dirty_mean']:.5f} vs 干净 {disc_g['clean_mean']:.5f}")
        mun_g = (mu * mask) / max((mu * mask).mean(), 1e-12)
        print(f"D3b 门控受限 μ_l（不可信层置 0，其余归一化到均值 1）：")
        print("     " + " ".join(f"{v:>6.3f}" for v in mun_g))

    q = a.out or os.path.join(RESULT_DIR, f"concept_drift_{a.tag}.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")
    print("（该文件的 d_layer / d_concept_class 即 exp_m1.py --drift-json 的输入）")


if __name__ == "__main__":
    main()
