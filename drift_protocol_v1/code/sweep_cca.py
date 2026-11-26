"""Diagnose the CCA regularisation on the real anchor features.

Red flag from the first real-data run: at LAYER 0 the top canonical correlation was
0.991 while retrieval accuracy was at chance (0.006). Layer 0 (patch embeddings for
the vision tower, sub-word embeddings for the text tower) cannot genuinely share 99%
of its linear variance across modalities. That signature is overfitting:
with d_vis=768 > n_fit=500 the sample covariance is rank deficient, and
lam = ridge * n = 0.01 * 500 = 5 leaves the ~270 null directions whitened to 1/5,
so CCA manufactures near-perfect but information-free canonical directions.

This script sweeps ridge / n_pca / k on the CACHED features (no re-encoding) and
reports, for each configuration:
  * acc at layer 0        (should be ~chance for any honest configuration)
  * acc at the last layer (the head readout gets 0.60 there)
  * mean acc over layers and how many layers clear 5x chance
  * rho_1 at layer 0      <- the overfitting tell-tale
  * the gain over the PCA-only control (does the cross-modal fitting buy anything?)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_real_anchor import (  # noqa: E402
    DEFAULT_ANCHOR, DEFAULT_CACHE, SPLIT_SEED, _eval_acc, pca_only,
)

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)


def load_cached(cache_dir: str, anchor_dir: str | None = None,
                readout: str = "raw", pool: str = "token",
                model: str = "ViT-B-32", pretrained: str = "openai"):
    """按 (模型, 读出, 池化, 锚点内容哈希) 定位缓存——与 exp_real_anchor 同一命名。"""
    import json

    if anchor_dir is None:
        anchor_dir = DEFAULT_ANCHOR
    with open(os.path.join(anchor_dir, "anchor.json"), encoding="utf-8") as f:
        ah = json.load(f)["content_hash"][:12]
    tag = f"{model}_{pretrained}_{readout}_{pool}_{ah}".replace("/", "-")
    p = os.path.join(cache_dir, f"feat_{tag}.npz")
    z = np.load(p)
    layers = sorted({int(k.split("_")[1]) for k in z.files})
    return {l: (z[f"vis_{l}"], z[f"txt_{l}"]) for l in layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--anchor", default=DEFAULT_ANCHOR)
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sweep_cca.json"))
    ap.add_argument("--ridges", default="0.01,0.1,0.3,1,3,10,100")
    ap.add_argument("--npca", default="none,256,128,64")
    ap.add_argument("--ks", default="16,32,64,128")
    ap.add_argument("--layers", default="all",
                    help="'all' 或逗号分隔的层号，用于快速网格")
    a = ap.parse_args()

    from layer_alignment import LinearCCA

    snap = load_cached(a.cache, a.anchor)
    L = len(snap)
    n = snap[0][0].shape[0]
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    fit_idx = np.sort(perm[:a.n_fit])
    ev_idx = np.sort(perm[a.n_fit:])
    thr = 5.0 / len(ev_idx)
    print(f"锚点集 {a.anchor}")
    print(f"锚点 {n}，层数 {L}；拟合 {len(fit_idx)} / 评估 {len(ev_idx)}；"
          f"有效层阈值 = 5×随机 = {thr:.4f}\n")

    eval_layers = (list(range(L)) if a.layers == "all"
                   else [int(v) for v in a.layers.split(",")])

    # 参考：head 读出头在各层的准确率（读缓存）
    head_snap = load_cached(a.cache, a.anchor, readout="head")
    zh = {f"vis_{l}": head_snap[l][0] for l in head_snap}
    zh.update({f"txt_{l}": head_snap[l][1] for l in head_snap})
    head_acc_all = np.array([_eval_acc(zh[f"vis_{l}"][ev_idx], zh[f"txt_{l}"][ev_idx])
                             for l in range(L)])
    head_acc = head_acc_all[eval_layers]

    cfgs = []
    ridges = [float(v) for v in a.ridges.split(",")]
    npcas = [None if v.strip().lower() in ("none", "") else int(v)
             for v in a.npca.split(",")]
    ks = [int(v) for v in a.ks.split(",")]
    for ridge in ridges:
        for n_pca in npcas:
            for k in ks:
                cfgs.append((ridge, n_pca, k))

    eval_layers = (list(range(L)) if a.layers == "all"
                   else [int(v) for v in a.layers.split(",")])
    print(f"配置数 {len(cfgs)}，评估层 {eval_layers}\n")
    print(f"{'ridge':>7}{'n_pca':>7}{'k':>5}{'acc@L0':>9}{'acc@L11':>9}"
          f"{'均值':>8}{'有效层':>7}{'rho1@L0':>9}{'rho1@L11':>10}"
          f"{'PCA-only':>10}{'增益':>8}{'秒':>6}")
    print("-" * 108)
    rows = []
    for ridge, n_pca, k in cfgs:
        t0 = time.time()
        accs, r1, pcs = [], [], []
        for l in eval_layers:
            Xf, Yf = snap[l][0][fit_idx], snap[l][1][fit_idx]
            Xe, Ye = snap[l][0][ev_idx], snap[l][1][ev_idx]
            c = LinearCCA(n_components=k, ridge=ridge, standardize=True,
                          n_pca=n_pca).fit(Xf, Yf)
            accs.append(_eval_acc(c.transform(X=Xe), c.transform(Y=Ye)))
            r1.append(float(c.rho[0]))
            pcs.append(_eval_acc(*pca_only(Xf, Yf, Xe, Ye, k)))
        accs, pcs = np.array(accs), np.array(pcs)
        d = {
            "ridge": ridge, "n_pca": n_pca, "k": k, "layers": eval_layers,
            "acc_L0": float(accs[0]), "acc_last": float(accs[-1]),
            "acc_mean": float(accs.mean()), "n_eff": int((accs > thr).sum()),
            "rho1_L0": r1[0], "rho1_last": r1[-1],
            "pca_only_mean": float(pcs.mean()),
            "gain_over_pca": float((accs - pcs).mean()),
            "accs": [float(v) for v in accs],
            "secs": round(time.time() - t0, 1),
        }
        rows.append(d)
        print(f"{ridge:>7.2f}{str(n_pca):>7}{k:>5}{accs[0]:>9.4f}{accs[-1]:>9.3f}"
              f"{accs.mean():>8.3f}{d['n_eff']:>5}/{len(eval_layers)}"
              f"{r1[0]:>9.3f}{r1[-1]:>10.3f}"
              f"{pcs.mean():>10.4f}{d['gain_over_pca']:>+8.4f}{d['secs']:>6.1f}")

    print("\n" + "=" * 108)
    print("参照：head 读出头 = " + " ".join(f"{v:.3f}" for v in head_acc))
    print("=" * 108)

    # ---- 配对打乱对照：rho 是在测对齐，还是在测过拟合？ ----
    # 把拟合集里的文本行随机置换，图文对应关系被彻底破坏。
    # 此时任何"真实"的跨模态线性相关都应当消失；若 rho 仍然很高，
    # 说明这个 rho 完全由 d > n 的容量过拟合产生，不能当作对齐强度。
    print("\n" + "=" * 108)
    print("配对打乱对照（打乱后 rho 仍高 ⇒ rho 测的是过拟合容量，不是跨模态对齐）")
    print("=" * 108)
    print(f"{'ridge':>7}{'n_pca':>7}{'k':>5}{'层':>4}{'真实 rho1':>11}"
          f"{'打乱 rho1':>11}{'真实 acc':>10}{'打乱 acc':>10}")
    print("-" * 62)
    ctrl = []
    for ridge in (0.01, 1.0, 10.0, 100.0):
        for n_pca in (None, 128):
            for k in (32,):
                for l in (0, L - 1):
                    Xf, Yf = snap[l][0][fit_idx], snap[l][1][fit_idx]
                    Xe, Ye = snap[l][0][ev_idx], snap[l][1][ev_idx]
                    c_real = LinearCCA(n_components=k, ridge=ridge, standardize=True,
                                       n_pca=n_pca).fit(Xf, Yf)
                    prng = np.random.default_rng(7)
                    Ysh = Yf[prng.permutation(len(Yf))]
                    c_perm = LinearCCA(n_components=k, ridge=ridge, standardize=True,
                                       n_pca=n_pca).fit(Xf, Ysh)
                    acc_real = _eval_acc(c_real.transform(X=Xe), c_real.transform(Y=Ye))
                    acc_perm = _eval_acc(c_perm.transform(X=Xe), c_perm.transform(Y=Ye))
                    ctrl.append({"ridge": ridge, "n_pca": n_pca, "k": k, "layer": l,
                                 "rho_real": float(c_real.rho[0]),
                                 "rho_shuffled": float(c_perm.rho[0]),
                                 "acc_real": float(acc_real),
                                 "acc_shuffled": float(acc_perm)})
                    print(f"{ridge:>7.2f}{str(n_pca):>7}{k:>5}{l:>4}"
                          f"{c_real.rho[0]:>11.3f}{c_perm.rho[0]:>11.3f}"
                          f"{acc_real:>10.4f}{acc_perm:>10.4f}")

    key = lambda d: (d["acc_mean"] - d["pca_only_mean"])
    best = max(rows, key=key)
    print(f"\n按「均值 − PCA-only」选出的最佳配置："
          f"ridge={best['ridge']}, n_pca={best['n_pca']}, k={best['k']}")
    print(f"  逐层准确率 = " + " ".join(f"{v:.3f}" for v in best["accs"]))
    print(f"  head 读出头 = " + " ".join(f"{v:.3f}" for v in head_acc))

    # 只看 rho 未被过拟合污染的配置
    honest = [d for d in rows if d["rho1_L0"] <= 0.4]
    print(f"\n层 0 的 rho1 ≤ 0.4（未被过拟合主导）的配置有 "
          f"{len(honest)}/{len(rows)} 个。")
    if honest:
        hb = max(honest, key=key)
        print(f"  其中按「均值 − PCA-only」最佳：ridge={hb['ridge']}, "
              f"n_pca={hb['n_pca']}, k={hb['k']}")
        print(f"    逐层 = " + " ".join(f"{v:.3f}" for v in hb["accs"]))
        print(f"    rho1@L0 = {hb['rho1_L0']:.3f}")

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"n_fit": int(len(fit_idx)), "n_eval": int(len(ev_idx)),
                   "thr": thr, "eval_layers": eval_layers,
                   "head_acc_all": [float(v) for v in head_acc_all],
                   "rows": rows, "perm_control": ctrl}, f,
                  ensure_ascii=False, indent=1)
    print(f"\n写入 {a.out}")


if __name__ == "__main__":
    main()
