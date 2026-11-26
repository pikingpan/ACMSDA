"""
shallow_probe.py
================
**浅层门控问题**的诊断。

问题
----
微调轨迹上，跨模态漂移集中在浅层（3 种子的漂移重心层 5.10，
而单模态漂移重心 7.94）。但自设的有效性门控（该层 CCA 检索准确率 > 5×随机）
在 t0 时**只有 2/12 层通过**——漂移最大的浅层恰恰在门控之外。

在断言"浅层耦合先坏"之前，必须先排除一个平凡的替代解释：

    **是不是用了一个容量主导的病态映射，把极小的表征变化放大了？**

依据：配对打乱对照显示层 0 的超额典型相关只有 0.070，
即那个 CCA 基里几乎没有跨模态内容。这样的基作用在 t≠t0 的数据上，
产生的剖面变化可能只是"把噪声重新排列"。

三个诊断
--------
D1 **空映射对照**（决定性）。在 t0 上用**配对打乱**的样本拟合 CCA，
    得到一组**不含任何跨模态信息**的映射；用它测同一个漂移。
    * 若浅层 d(real) ≈ d(null) ⇒ 浅层漂移是容量假象，门控是对的。
    * 若 d(real) ≫ d(null) ⇒ 浅层漂移反映真实的耦合变化，门控过严。

D2 **免映射的二阶剖面**。不拟合任何东西：
    K^X = 双中心(X X^T)，逐行归一化；C~ = K^X (K^Y)^T
    ——"两项跨模态相似，当且仅当它们与同一批锚点相似"。
    该构造对任意维度都有定义，无参数可过拟合，因此**不需要门控**。
    若它在浅层也有明显漂移，则不仅浅层结论成立，连门控都可以去掉。

D3 **原理化的门控**。当前阈值"5×随机"是拍出来的。
    正确的零假设是"该层没有跨模态结构"，其对照量就是打乱映射的准确率。
    用 acc(real) 与 acc(null) 的差（配对打乱基准）取代拍出来的倍数。

用法
----
    python shallow_probe.py                    # 分析 clean 与 noise70
    python shallow_probe.py --tags clean
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driftmetrics import (  # noqa: E402
    cka_linear, cosine_profile, double_center, l2norm, profile_drift,
)
from layer_alignment import LinearCCA, zeroshot_accuracy  # noqa: E402

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
FEAT_DIR = os.path.join(ROOT, "data", "trajectory_feats")
RESULT_DIR = os.path.join(ROOT, "results")
SPLIT_SEED = 20260923
CCA_K, CCA_RIDGE = 64, 10.0


# --------------------------------------------------------------------------
# 免映射的二阶跨模态剖面
# --------------------------------------------------------------------------


def second_order_profile(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """无参数、无维度匹配的跨模态剖面。

    ``C~_ij = cos(第 i 张图的"与全体锚点相似度"行, 第 j 条文本的同一行)``

    含义：**两项跨模态相似，当且仅当它们与同一批锚点相似。**
    这正是 CKA / RSA 的思路——比较的是**关系结构**而非特征向量本身，
    因此不需要两塔共享空间，也不需要拟合任何参数。
    """
    Kx = double_center(np.asarray(X, float) @ np.asarray(X, float).T)
    Ky = double_center(np.asarray(Y, float) @ np.asarray(Y, float).T)
    return l2norm(Kx) @ l2norm(Ky).T


def _std_fit(X):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return mu, np.where(sd < 1e-12, 1.0, sd)


def random_projections(Xfit, Yfit, k: int, seed: int = 0):
    """各模态独立的随机投影（标准化后）——"任意映射"的基线。"""
    rng = np.random.default_rng(seed)
    out = []
    for Z in (Xfit, Yfit):
        mu, sd = _std_fit(Z)
        W = rng.normal(size=(Z.shape[1], k)) / np.sqrt(Z.shape[1])
        out.append((mu, sd, W))
    return out


def _apply(pack, Z):
    mu, sd, W = pack
    return ((Z - mu) / sd) @ W


# --------------------------------------------------------------------------
# 单条轨迹的诊断
# --------------------------------------------------------------------------


def probe(tag: str, step_end: int | None = None, n_fit: int = 500,
          k: int = CCA_K, ridge: float = CCA_RIDGE, verbose: bool = True) -> dict:
    from train_trajectory import load_step_feats

    with open(os.path.join(RESULT_DIR, f"trajectory_{tag}.json"),
              encoding="utf-8") as f:
        traj = json.load(f)
    steps = [r["step"] for r in traj["trajectory"]]
    s0, sT = steps[0], (step_end if step_end is not None else steps[-1])
    if sT not in steps:
        sT = steps[-1]

    _, raw0 = load_step_feats(FEAT_DIR, tag, s0)
    _, rawT = load_step_feats(FEAT_DIR, tag, sT)
    L = len(raw0)

    n = raw0[0][0].shape[0]
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    fit, ev = np.sort(perm[:n_fit]), np.sort(perm[n_fit:])
    thr5 = 5.0 / len(ev)

    if verbose:
        print(f"\n{'=' * 104}")
        print(f"浅层诊断　tag={tag}　步 {s0} → {sT}　"
              f"拟合 {len(fit)} / 评估 {len(ev)}")
        print(f"{'=' * 104}")

    rows = []
    for l in range(L):
        X0, Y0 = raw0[l]
        XT, YT = rawT[l]
        X0f, Y0f = X0[fit], Y0[fit]
        X0e, Y0e = X0[ev], Y0[ev]
        XTe, YTe = XT[ev], YT[ev]

        # --- 三种映射 ---
        real = LinearCCA(n_components=k, ridge=ridge, standardize=True
                         ).fit(X0f, Y0f)
        shuf = np.random.default_rng(7).permutation(len(Y0f))
        null = LinearCCA(n_components=k, ridge=ridge, standardize=True
                         ).fit(X0f, Y0f[shuf])
        rp = random_projections(X0f, Y0f, k, seed=0)

        def drift_through(proj) -> float:
            C0 = cosine_profile(proj(X0e, "x"), proj(Y0e, "y"))
            CT = cosine_profile(proj(XTe, "x"), proj(YTe, "y"))
            return profile_drift(C0, CT)

        def acc_through(proj) -> float:
            """在 t0 上该映射的检索准确率——该层"是否真有跨模态结构"的读数。"""
            S = cosine_profile(proj(X0e, "x"), proj(Y0e, "y"))
            return float(np.mean(np.argmax(S, axis=1) == np.arange(len(X0e))))

        class _W:
            def __init__(self, a, mode):
                self.a, self.mode = a, mode

            def __call__(self, Z, tower):
                if self.mode == "random":
                    return _apply(self.a[0 if tower == "x" else 1], Z)
                # LinearCCA.transform 的关键字是大写 X / Y
                return self.a.transform(**{"X" if tower == "x" else "Y": Z})

        real_p = _W(real, "cca")
        null_p = _W(null, "cca")
        rand_p = _W(rp, "random")

        d_real = drift_through(real_p)
        d_null = drift_through(null_p)
        d_rand = drift_through(rand_p)
        a_real = acc_through(real_p)
        a_null = acc_through(null_p)
        a_rand = acc_through(rand_p)

        # --- 免映射的二阶剖面 ---
        C02 = second_order_profile(X0e, Y0e)
        CT2 = second_order_profile(XTe, YTe)
        d_2nd = profile_drift(C02, CT2)
        a_2nd = float(np.mean(np.argmax(C02, axis=1) == np.arange(len(X0e))))
        # 二阶剖面的打乱基准（把文本行打乱后重算，破坏对应关系）
        Ysh = Y0e[np.random.default_rng(11).permutation(len(Y0e))]
        a_2nd_null = float(np.mean(
            np.argmax(second_order_profile(X0e, Ysh), axis=1)
            == np.arange(len(X0e))))

        # --- 免映射的标量：线性 CKA 及其变化 ---
        cka0 = cka_linear(X0e, Y0e)
        ckaT = cka_linear(XTe, YTe)

        rows.append({
            "layer": l,
            "acc_real": a_real, "acc_null": a_null, "acc_rand": a_rand,
            "excess_acc": a_real - a_null,
            "d_real": d_real, "d_null": d_null, "d_rand": d_rand,
            "d_ratio": d_real / max(d_null, 1e-12),
            "d_2nd": d_2nd, "acc_2nd": a_2nd, "acc_2nd_null": a_2nd_null,
            "excess_acc_2nd": a_2nd - a_2nd_null,
            "cka0": cka0, "ckaT": ckaT, "d_cka": abs(ckaT - cka0),
        })

    A = lambda key: np.array([r[key] for r in rows])       # noqa: E731

    if verbose:
        print(f"\nD1/D3　门控是否过严：真实映射 vs **配对打乱**映射（无跨模态信息）")
        hdr = (f"{'层':>3}{'acc(real)':>11}{'acc(null)':>11}{'超额acc':>9}"
               f"{'d(real)':>10}{'d(null)':>10}{'d(rand)':>10}{'real/null':>11}")
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            flag = ""
            if r["excess_acc"] <= 0.002 and r["d_ratio"] < 1.5:
                flag = "  ← 无信号且漂移≈空映射"
            elif r["excess_acc"] <= 0.002:
                flag = "  ← 无信号但漂移更大"
            print(f"{r['layer']:>3}{r['acc_real']:>11.4f}{r['acc_null']:>11.4f}"
                  f"{r['excess_acc']:>+9.4f}{r['d_real']:>10.4f}{r['d_null']:>10.4f}"
                  f"{r['d_rand']:>10.4f}{r['d_ratio']:>11.2f}{flag}")
        print("-" * len(hdr))
        print(f"（评估子集随机水平 = {1 / len(ev):.4f}；"
              f"旧门控阈值 5×随机 = {thr5:.4f}）")

        print(f"\nD2　免映射的二阶剖面（无参数，故无需门控）")
        hdr2 = (f"{'层':>3}{'acc(2nd)':>11}{'打乱基准':>11}{'超额':>9}"
                f"{'d(2nd)':>10}{'d(CCA)':>10}{'CKA@t0':>10}{'CKA@末':>10}{'|ΔCKA|':>10}")
        print(hdr2)
        print("-" * len(hdr2))
        for r in rows:
            print(f"{r['layer']:>3}{r['acc_2nd']:>11.4f}{r['acc_2nd_null']:>11.4f}"
                  f"{r['excess_acc_2nd']:>+9.4f}{r['d_2nd']:>10.4f}"
                  f"{r['d_real']:>10.4f}{r['cka0']:>10.4f}{r['ckaT']:>10.4f}"
                  f"{r['d_cka']:>10.4f}")
        print("-" * len(hdr2))

    # ---- 判定 ----
    com = lambda v: float(np.sum(np.arange(L) * np.asarray(v))  # noqa: E731
                          / max(np.sum(np.asarray(v)), 1e-12))
    verdict = {
        "tag": tag, "step_end": sT, "n_eval": int(len(ev)), "L": L,
        "thr5": thr5,
        "rows": rows,
        "com_d_real": com(A("d_real")),
        "com_d_null": com(A("d_null")),
        "com_d_2nd": com(A("d_2nd")),
        "com_d_rand": com(A("d_rand")),
        "n_layers_acc_real_beats_null": int((A("excess_acc") > 0.002).sum()),
        "n_layers_2nd_beats_null": int((A("excess_acc_2nd") > 0.002).sum()),
        "n_layers_gated_old": int((A("acc_real") > thr5).sum()),
    }
    if verbose:
        print(f"\n{'=' * 104}\n判定\n{'=' * 104}")
        print(f"1) 旧门控（acc(real) > 5×随机）通过 {verdict['n_layers_gated_old']}/{L} 层")
        print(f"   原理化门控（acc(real) 显著高于 acc(null)，超 0.002）通过 "
              f"{verdict['n_layers_acc_real_beats_null']}/{L} 层")
        print(f"2) 漂移重心层：真实映射 {verdict['com_d_real']:.2f}　"
              f"空映射 {verdict['com_d_null']:.2f}　"
              f"随机投影 {verdict['com_d_rand']:.2f}　"
              f"二阶免映射 {verdict['com_d_2nd']:.2f}")
        shallow = slice(0, 4)
        dr, dn = A("d_real")[shallow].mean(), A("d_null")[shallow].mean()
        print(f"3) **浅层（0–3）关键对照**：d(real) = {dr:.4f}，"
              f"d(null) = {dn:.4f}，比值 {dr / max(dn, 1e-12):.2f}×")
        if dr / max(dn, 1e-12) < 1.3:
            print("   ⇒ **浅层漂移基本是空映射的容量假象**：门控是对的，")
            print("     不应把浅层的大漂移解释为'跨模态耦合先坏'。")
        elif dr / max(dn, 1e-12) < 2.0:
            print("   ⇒ 浅层漂移**部分**来自真实耦合变化，但仍被容量放大。")
            print("     可报告但必须同时给出空映射基线作对照。")
        else:
            print("   ⇒ **浅层漂移显著高于空映射**：是真实的耦合变化，旧门控过严。")
        d2 = A("d_2nd")[shallow].mean()
        print(f"4) 二阶免映射在浅层的漂移 = {d2:.4f}，"
              f"其重心层 {verdict['com_d_2nd']:.2f}")
        if (A("excess_acc_2nd") > 0.002).sum() >= 10:
            print(f"   ⇒ 二阶剖面在 {(A('excess_acc_2nd') > 0.002).sum()}/{L} 层"
                  f"显著高于打乱基准，**可作为免门控的第二读数**。")
        else:
            print(f"   ⇒ 二阶剖面只在 {(A('excess_acc_2nd') > 0.002).sum()}/{L} 层"
                  f"显著，不能替代 CCA 读数。")
    return verdict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="clean,noise70")
    ap.add_argument("--step-end", type=int, default=None)
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--k", type=int, default=CCA_K)
    ap.add_argument("--ridge", type=float, default=CCA_RIDGE)
    a = ap.parse_args()

    out = []
    for t in a.tags.split(","):
        t = t.strip()
        if not os.path.exists(os.path.join(RESULT_DIR, f"trajectory_{t}.json")):
            print(f"[跳过] {t}：没有轨迹结果")
            continue
        out.append(probe(t, step_end=a.step_end, n_fit=a.n_fit, k=a.k,
                         ridge=a.ridge))

    if len(out) >= 2:
        print(f"\n{'=' * 104}\n跨条件对照（浅层 0–3 均值）\n{'=' * 104}")
        print(f"{'条件':<12}{'d(real)':>10}{'d(null)':>10}{'比值':>8}"
              f"{'d(2nd)':>10}{'重心(real)':>12}{'重心(null)':>12}{'重心(2nd)':>12}")
        print("-" * 88)
        for v in out:
            sh = slice(0, 4)
            dr = np.mean([r["d_real"] for r in v["rows"][sh]])
            dn = np.mean([r["d_null"] for r in v["rows"][sh]])
            d2 = np.mean([r["d_2nd"] for r in v["rows"][sh]])
            print(f"{v['tag']:<12}{dr:>10.4f}{dn:>10.4f}{dr / max(dn, 1e-12):>8.2f}"
                  f"{d2:>10.4f}{v['com_d_real']:>12.2f}{v['com_d_null']:>12.2f}"
                  f"{v['com_d_2nd']:>12.2f}")
        print("-" * 88)

    p = os.path.join(RESULT_DIR, "shallow_probe.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {p}")
