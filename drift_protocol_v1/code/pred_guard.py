"""
pred_guard.py
=============
**预测级一致性 state guard**（第三个守卫）。

为什么需要它：与既有守卫的分工
------------------------------
| 守卫 | 级别 | 它发现什么失效 |
|---|---|---|
| **eRank** | 表示级（单模态） | 某个模态的表示**秩塌缩**（信息量退化） |
| **自检索准确率** | 表示级（实例级跨模态） | **实例对应**被破坏（锚点找不到自己的配对） |
| **本守卫 = 类别预测不一致率** | **预测级（跨模态语义）** | 两塔的**类边界/语义分家** |

第三种是一个既有守卫**看不见**的失效模式：两塔各自的几何都健康
（eRank 正常、自检索仍在），但对同一批锚点给出**不同的类别预测**。
C5 已证漂移是**模态特异**的（$\mathcal D^{XX}$ vs $\mathcal D^{YY}$ 不同），
所以"两塔各自健康、语义却分家"是应当被显式监测的情形。

设计纪律
--------
1. **只在末层读**：C4 已证概念读出头在中间层无效（0.4716 vs 其余 $\le0.007$）。
   中间层也一并输出，用来**自证**这一点。
2. **不用绝对阈值，用配对差**：$\Delta=\text{disagree}(t_1)-\text{disagree}(t_0)$，
   同一批锚点 ⇒ 无分布假设。
3. **必须给地板**：$\Delta$ 的噪声地板用**锚点 bootstrap** 估计。
4. **另给一个独立参照**：跨锚点置换文本塔预测 ⇒ "两个独立预测器"的不一致率。
5. **零 GPU 且低内存**：`head_params()` 用 `device="cpu"`；投影**一次算完并复用**
   （初版在 bootstrap 里重复投影四次、全程 float64，触发 Windows
   `OSError 1455 页面文件太小`）。现在用 float32 且只投影一次，并**校验
   float32 与 concept_space 的 float64 路径数值等价**。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
ROOT = os.path.dirname(CODE_DIR)
FEAT_DIR = os.path.join(ROOT, "data", "expm1_feats")
RESULT_DIR = os.path.join(ROOT, "results")
DEFAULT_ANCHOR = os.path.join(ROOT, "data", "anchor_cub5794")
EPS_LN = 1e-5


# --------------------------------------------------------------------------
# float32 投影（低内存版）+ 与 concept_space 的 float64 路径等价性校验
# --------------------------------------------------------------------------


def _ln32(X, w, b):
    mu = X.mean(axis=-1, keepdims=True)
    var = X.var(axis=-1, keepdims=True)
    return (X - mu) / np.sqrt(var + EPS_LN) * w + b


def _l2(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12)


def proj_vis32(V, p):
    Z = _ln32(V.astype(np.float32), p["vis_ln_w"].astype(np.float32),
              p["vis_ln_b"].astype(np.float32))
    return (Z @ p["vis_proj"].astype(np.float32)).astype(np.float32)


def proj_txt32(T, p):
    Z = _ln32(T.astype(np.float32), p["txt_ln_w"].astype(np.float32),
              p["txt_ln_b"].astype(np.float32))
    return (Z @ p["txt_proj"].astype(np.float32)).astype(np.float32)


def verify_equivalence(V, T, p, verbose=True):
    """小样本上比对 float32 自实现与 concept_space 的 float64 路径。"""
    from concept_space import project_text, project_vision

    n = min(128, V.shape[0])
    dv = np.abs(proj_vis32(V[:n], p) - project_vision(V[:n], p)).max()
    dt = np.abs(proj_txt32(T[:n], p) - project_text(T[:n], p)).max()
    ok = dv < 1e-3 and dt < 1e-3
    if verbose:
        print(f"[equiv] float32 vs float64：视觉 max|Δ|={dv:.2e}　"
              f"文本 max|Δ|={dt:.2e}　{'✅' if ok else '❌ 不通过'}")
    if not ok:
        raise SystemExit("float32 投影与 float64 路径不等价，拒绝继续")
    return dv, dt


def load_head_params(cache: str | None = None):
    from concept_space import head_params

    if cache and os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    p, _tok, model = head_params()          # 内部 device="cpu"
    del model
    gc.collect()
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, **p)
    return p


def load_concept_texts(anchor_dir: str, feat_dir: str):
    """按 sha1 缓存键直接读概念文本特征（命中时不碰 tokenizer/模型）。"""
    from concept_space import class_texts

    texts, order, _ = class_texts(anchor_dir)
    key = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()[:12]
    path = os.path.join(feat_dir, f"concept_texts_{key}.npz")
    if not os.path.exists(path):
        raise SystemExit(
            f"缺概念文本特征缓存 {path}\n"
            f"（需先跑一次 concept_space.py；本脚本刻意不加载模型）")
    Tc = np.load(path)["txt"]
    if Tc.shape[0] != len(texts):
        raise SystemExit(f"缓存条数 {Tc.shape[0]} != 概念数 {len(texts)}")
    return Tc, np.asarray(order)


# --------------------------------------------------------------------------
# (a) 秩相关版守卫 —— 不饱和，且是 C2 秩归一化剖面在预测层的类比
# --------------------------------------------------------------------------


def class_scores_max(S, lab_idx, C):
    """(n, n) 相似度 → (n, C) 类分数：对每类取**最近成员**的相似度。

    "该锚点离类 $c$ 有多近"用最近邻而不是均值：类内多模态（不同姿态/背景）时
    均值会被摊平，最近邻才是"这一类里有像它的吗"。
    """
    n = S.shape[0]
    out = np.full((n, C), -np.inf, dtype=np.float32)
    for c in range(C):
        idx = np.where(lab_idx == c)[0]
        if len(idx):
            out[:, c] = S[:, idx].max(axis=1)
    return out


def rank_rows(X):
    """逐行给**序数秩**（并列给不同秩，近似）。"""
    n, m = X.shape
    order = np.argsort(X, axis=1, kind="stable")
    ranks = np.empty((n, m), dtype=np.float32)
    rows = np.arange(n)[:, None]
    ranks[rows, order] = np.arange(m, dtype=np.float32)[None, :]
    return ranks


def row_pearson(R1, R2):
    """逐行相关（用于秩矩阵 ⇒ Spearman）。"""
    A = R1 - R1.mean(axis=1, keepdims=True)
    B = R2 - R2.mean(axis=1, keepdims=True)
    num = (A * B).sum(axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    return num / np.maximum(den, 1e-12)


def rank_rho(V, T, lab_idx, C, layer, chunk: int = 2048):
    """每个锚点上"两向类排序的一致度"（Spearman），返回 (n,)。

    为什么用秩相关而不是 top-1 不一致率
    ----------------------------------
    实测 top-1 不一致率在 t0 就已 **0.953**、独立预测器水平 0.995——
    统计量贴着上限 1.0，**没有动态范围**（因为 200 类上两向都弱，
    两个近随机的预测器几乎必然不一致）。秩相关不饱和。
    它是 C2 的"**秩归一化剖面测形状而非幅度**"在**预测层**的类比。
    """
    n = V.shape[0]
    s_i2t = np.empty((n, C), dtype=np.float32)
    s_t2i = np.empty((n, C), dtype=np.float32)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        S = V[st:en, layer, :] @ T[:, layer, :].T          # i2t 块
        s_i2t[st:en] = class_scores_max(S, lab_idx, C)
        s_t2i[st:en] = class_scores_max(S.T, lab_idx, C)   # t2i
    del S
    gc.collect()
    R1, R2 = rank_rows(s_i2t), rank_rows(s_t2i)
    return row_pearson(R1, R2)


def rank_delta(V0, T0, V1, T1, lab_idx, C, layer, seed=0, n_rep=8):
    """返回 (rho_t0, rho_t1, Δ, 配对解析 SE, 置换地板)。

    置换地板：把锚点 $i$ 的 i2t 排序与锚点 $\\pi(i)$ 的 t2i 排序配对
    ⇒ 破坏配对、保留边际 ⇒ 期望 rho ≈ 0，用来证明配对 rho 确实来自配对。
    """
    r0 = rank_rho(V0, T0, lab_idx, C, layer)
    r1 = rank_rho(V1, T1, lab_idx, C, layer)
    diff = r1 - r0
    n = len(diff)
    se = float(diff.std(ddof=1) / np.sqrt(n))
    # 置换地板：类分数只算一次，之后只重排配对
    S = V1[:, layer, :] @ T1[:, layer, :].T
    s_a = class_scores_max(S, lab_idx, C)
    s_b = class_scores_max(S.T, lab_idx, C)
    del S
    gc.collect()
    Ra, Rb = rank_rows(s_a), rank_rows(s_b)
    rng = np.random.default_rng(seed)
    floors = [float(row_pearson(Ra, Rb[rng.permutation(n)]).mean())
              for _ in range(n_rep)]
    return (float(r0.mean()), float(r1.mean()), float(diff.mean()), se,
            float(np.mean(floors)))


def guard_rows(Vh, Th, Ch, lab_idx):
    """在**已投影并 L2 归一化**的张量上逐层算守卫量。"""
    L = Vh.shape[1]
    rows = []
    for l in range(L):
        y_i = (Vh[:, l, :] @ Ch[:, l, :].T).argmax(1)
        y_t = (Th[:, l, :] @ Ch[:, l, :].T).argmax(1)
        ok_i, ok_t = (y_i == lab_idx), (y_t == lab_idx)
        rows.append({
            "layer": l,
            "acc_img": float(ok_i.mean()),
            "acc_txt": float(ok_t.mean()),
            "disagree": float((y_i != y_t).mean()),
            "both_correct": float((ok_i & ok_t).mean()),
            "both_wrong": float((~ok_i & ~ok_t).mean()),
            "mixed": float((ok_i ^ ok_t).mean()),
        })
    return rows


def retrieval_guard(A, B, labels, layer, chunk: int = 1024):
    """**检索式**预测一致守卫（在指定层）。

    为什么不用"caption 匹配类名"
    ---------------------------
    初版用 $\\arg\\max_c\\langle\\text{caption}_i,\\ \\text{class\\_name}_c\\rangle$ 做文本侧预测，
    实测 t0 末层 `acc_img = 0.4716` 而 `acc_txt = 0.0282`（chance 0.005）——
    因为锚点文本是**整句 caption**、不是类名原型，这个匹配本来就弱。
    于是"不一致率"被这个**构造性不对称**主导（t0 就有 0.978），不能当守卫。

    正确口径是**检索式**、且两向对称：
    * $\\hat y_{i2t}(i)$ = 图像 $i$ 检索到的 top-1 caption 的**类标签**；
    * $\\hat y_{t2i}(i)$ = caption $i$ 检索到的 top-1 图像的**类标签**；
    * 守卫量 = 两者**不一致率**。

    与 `exp_m1` 里 anchor bench 的 `class_acc` 同一口径，也与既有
    "自检索准确率"守卫**不重复**：那个测实例身份，这个测**两向语义是否分家**。

    分块算相似度以压低峰值内存（$n=5640$ 时全矩阵 127 MB，内存紧张时会失败）。
    """
    a, b = A[:, layer, :], B[:, layer, :]
    n = a.shape[0]
    y_i2t = np.empty(n, dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        y_i2t[s:e] = (a[s:e] @ b.T).argmax(1)
    y_t2i = np.empty(n, dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        y_t2i[s:e] = (b[s:e] @ a.T).argmax(1)
    li, lt = labels[y_i2t], labels[y_t2i]
    return {
        "layer": int(layer),
        "acc_i2t": float((li == labels).mean()),
        "acc_t2i": float((lt == labels).mean()),
        "disagree": float((li != lt).mean()),
        "both_correct": float(((li == labels) & (lt == labels)).mean()),
        "both_wrong": float(((li != labels) & (lt != labels)).mean()),
        "mixed": float(((li == labels) ^ (lt == labels)).mean()),
    }


def _disagree_indicator(A, B, labels, layer):
    a, b = A[:, layer, :], B[:, layer, :]
    li = labels[(a @ b.T).argmax(1)]
    lt = labels[(b @ a.T).argmax(1)]
    return (li != lt).astype(np.float32)


def retrieval_delta(A0, B0, A1, B1, labels, layer):
    """配对差的**解析** SE（不需要 bootstrap）。

    $\\Delta_i = \\mathbb{1}[\\text{disagree}_{t_1}(i)] - \\mathbb{1}[\\text{disagree}_{t_0}(i)]$，
    $\\mathrm{SE} = \\mathrm{sd}(\\Delta_i)/\\sqrt n$。
    这是**配对**差的标准误，精确且只花两次矩阵乘——
    400 次 bootstrap 要 400 次 $n\\times n$ 矩阵乘，在 CPU 上不可行。
    """
    d0i = _disagree_indicator(A0, B0, labels, layer)
    d1i = _disagree_indicator(A1, B1, labels, layer)
    diff = d1i - d0i
    n = len(diff)
    return (float(d0i.mean()), float(d1i.mean()), float(diff.mean()),
            float(diff.std(ddof=1) / np.sqrt(n)), diff)


def retrieval_perm_null(A, B, labels, layer, n_rep=20, seed=0):
    """跨锚点置换一侧的检索标签 ⇒ "两个独立检索器"的不一致率。"""
    a, b = A[:, layer, :], B[:, layer, :]
    y_i2t = labels[(a @ b.T).argmax(1)]
    y_t2i = labels[(b @ a.T).argmax(1)]
    rng = np.random.default_rng(seed)
    vals = [(y_i2t != y_t2i[rng.permutation(len(y_t2i))]).mean()
            for _ in range(n_rep)]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def permutation_null(Vh, Th, Ch, layer, n_rep=20, seed=0):
    """（诊断用）跨锚点置换文本塔的**类名**预测 ⇒ 独立预测器的不一致率。"""
    rng = np.random.default_rng(seed)
    y_i = (Vh[:, layer, :] @ Ch[:, layer, :].T).argmax(1)
    y_t = (Th[:, layer, :] @ Ch[:, layer, :].T).argmax(1)
    vals = [(y_i != y_t[rng.permutation(len(y_t))]).mean()
            for _ in range(n_rep)]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def bootstrap_delta(V0h, T0h, V1h, T1h, Ch, layer, n_boot=400, seed=0):
    """末层 Δ = disagree(t1) − disagree(t0) 的锚点 bootstrap SE。

    投影在调用前**已经做完**（初版在这里重复投影四次，导致内存耗尽）。
    """
    A0, B0 = V0h[:, layer, :], T0h[:, layer, :]
    A1, B1 = V1h[:, layer, :], T1h[:, layer, :]
    C = Ch[:, layer, :]

    def dis(A, B, idx):
        return float(((A[idx] @ C.T).argmax(1)
                      != (B[idx] @ C.T).argmax(1)).mean())

    n = len(A0)
    allidx = np.arange(n)
    d0, d1 = dis(A0, B0, allidx), dis(A1, B1, allidx)
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        bs[k] = dis(A1, B1, idx) - dis(A0, B0, idx)
    return d0, d1, float(d1 - d0), float(bs.std(ddof=1))


# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--anchor-dir", default=DEFAULT_ANCHOR)
    ap.add_argument("--feat-dir", default=FEAT_DIR)
    ap.add_argument("--n-boot", type=int, default=400,
                    help="已弃用（改用配对解析 SE），保留以免破坏旧命令行")
    ap.add_argument("--n-anchor", type=int, default=0,
                    help="锚点子采样数（0=全部）。内存紧张时用小值；"
                         "t0/t1 用**同一批索引**，配对不破。")
    ap.add_argument("--seed", type=int, default=20261002)
    ap.add_argument("--mode", default="both",
                    choices=["binary", "rank", "both"],
                    help="binary=top-1 不一致率（实测饱和，仅作对照）；"
                         "rank=两向类排序秩相关（推荐）；both=都算")
    a = ap.parse_args()

    import concept_drift

    print("=" * 100)
    print("预测级一致性 guard　（类别预测不一致率；零 GPU）")
    print("=" * 100)

    p = load_head_params(os.path.join(a.feat_dir, "head_params.npz"))
    Tc, order = load_concept_texts(a.anchor_dir, a.feat_dir)
    V0, T0, labels = concept_drift.t0_anchor_features(a.anchor_dir,
                                                      verbose=False)
    verify_equivalence(V0, T0, p)
    C = Tc.shape[0]
    lab2idx = {int(l): i for i, l in enumerate(order)}
    lab_idx = np.array([lab2idx[int(l)] for l in labels])
    if a.n_anchor and a.n_anchor < V0.shape[0]:
        sel = np.sort(np.random.default_rng(a.seed).choice(
            V0.shape[0], size=a.n_anchor, replace=False))
        V0, T0, labels, lab_idx = V0[sel], T0[sel], labels[sel], lab_idx[sel]
        sel_note = f"**子采样 {a.n_anchor}**（seed {a.seed}）"
    else:
        sel = None
        sel_note = "全部"
    print(f"锚点 {V0.shape[0]}（{sel_note}）　层数 {V0.shape[1]}　概念 {C}　"
          f"映射完整={len(lab2idx) == C}　随机水平={1 / C:.4f}")

    V0h = _l2(proj_vis32(V0, p))
    T0h = _l2(proj_txt32(T0, p))
    del V0, T0
    gc.collect()
    Ch = _l2(proj_txt32(Tc, p))
    rows0 = guard_rows(V0h, T0h, Ch, lab_idx)

    print(f"\n[t0 参照] 逐层（中间层应≈随机 ⇒ 只有末层可读）")
    print("  层    acc_img  acc_txt  disagree   both_ok  both_bad   mixed")
    for r in rows0:
        print(f"  {r['layer']:>2}   {r['acc_img']:>7.4f}  {r['acc_txt']:>7.4f}"
              f"  {r['disagree']:>8.4f}  {r['both_correct']:>8.4f}"
              f"  {r['both_wrong']:>8.4f}  {r['mixed']:>6.4f}")
    L = len(rows0)

    out = {"anchor_dir": a.anchor_dir, "n_classes": C,
           "n_anchor": int(V0h.shape[0]), "t0": rows0, "runs": {}}
    for tag in a.tag:
        zp = os.path.join(a.feat_dir, f"{tag}_anchor.npz")
        if not os.path.exists(zp):
            print(f"\n[跳过] 缺 {zp}")
            continue
        z = np.load(zp)
        V1, T1, lab1 = z["vis"], z["txt"], z["labels"]
        if sel is not None:
            V1, T1, lab1 = V1[sel], T1[sel], lab1[sel]
        if not np.array_equal(labels, lab1):
            print(f"\n[跳过] {tag}：标签不一致")
            continue
        V1h = _l2(proj_vis32(V1, p))
        T1h = _l2(proj_txt32(T1, p))
        del V1, T1, z
        gc.collect()
        rows1 = guard_rows(V1h, T1h, Ch, lab_idx)

        # ---- 主守卫：检索式预测一致（末层）----
        g0 = retrieval_guard(V0h, T0h, labels, L - 1)
        g1 = retrieval_guard(V1h, T1h, labels, L - 1)
        d0, d1, delta, se, _ = retrieval_delta(V0h, T0h, V1h, T1h,
                                               labels, L - 1)
        pn, psd = retrieval_perm_null(V1h, T1h, labels, L - 1)

        print(f"\n[{tag}]　主守卫 = 检索式预测一致（末层 第 {L - 1} 层）")
        print(f"  {'':16}{'acc_i2t':>9}{'acc_t2i':>9}{'disagree':>10}"
              f"{'both_ok':>9}{'both_bad':>9}{'mixed':>8}")
        for nm, g in (("t0", g0), ("t1", g1)):
            print(f"  {nm:16}{g['acc_i2t']:>9.4f}{g['acc_t2i']:>9.4f}"
                  f"{g['disagree']:>10.4f}{g['both_correct']:>9.4f}"
                  f"{g['both_wrong']:>9.4f}{g['mixed']:>8.4f}")
        ratio = abs(delta) / se if se > 0 else float("nan")
        print(f"  Δdisagree = {delta:+.4f} ± {se:.4f}"
              f"（**配对解析 SE**，非 bootstrap）　|Δ|/SE = {ratio:.2f}")
        print(f"  置换零假设（跨锚点打乱一侧检索标签）= {pn:.4f} ± {psd:.4f}"
              f"　⇒ t1 配对不一致 {g1['disagree']:.4f} vs 独立水平 {pn:.4f}")
        print(f"  mixed 高 = 模态不对称（一向对一向错）")
        verdict = ("超过 3SE，视为**预测级漂移**"
                   if se > 0 and abs(delta) > 3 * se
                   else "在 3SE 内，**未检出预测级漂移**")
        print(f"  ⇒ {verdict}")

        # ---- 诊断：类名预测（自证中间层不可读，且暴露 caption≠类名）----
        r0, r1 = rows0[-1], rows1[-1]
        print(f"  [诊断·类名预测] t0 acc_img {r0['acc_img']:.4f} / "
              f"acc_txt {r0['acc_txt']:.4f}；t1 acc_img {r1['acc_img']:.4f} / "
              f"acc_txt {r1['acc_txt']:.4f}")
        print(f"     （acc_txt 贴着 chance 是构造性的：锚点文本是整句 caption、"
              f"不是类名原型）")

        # ---- (a) 秩相关版主守卫（不饱和）----
        if a.mode in ("rank", "both"):
            r0, r1, drho, se_r, floor = rank_delta(V0h, T0h, V1h, T1h,
                                                   lab_idx, C, L - 1)
            ratio_r = abs(drho) / se_r if se_r > 0 else float("nan")
            print(f"  [秩相关守卫] 两向 200 类排序的 Spearman 一致度")
            print(f"    t0 rho = {r0:+.4f}　t1 rho = {r1:+.4f}"
                  f"　Δrho = {drho:+.4f} ± {se_r:.4f}　|Δ|/SE = {ratio_r:.2f}")
            print(f"    置换地板（打乱锚点配对）= {floor:+.4f}"
                  f"　⇒ 配对 rho 远高于地板才说明秩一致来自配对")
            v_r = ("**秩一致度显著变化**（%+.3f）" % drho
                   if se_r > 0 and abs(drho) > 3 * se_r
                   else "秩一致度在 3SE 内（稳定）")
            print(f"    ⇒ {v_r}")
            out.setdefault("rank_guard", {})[tag] = {
                "rho_t0": r0, "rho_t1": r1, "delta": drho, "se": se_r,
                "ratio": ratio_r, "perm_floor": floor, "verdict": v_r}

        out["runs"][tag] = {
            "guard_t0": g0, "guard_t1": g1,
            "delta": delta, "se": se, "ratio": ratio,
            "perm_null": pn, "perm_sd": psd, "verdict": verdict,
            "classname_last_t0": rows0[-1], "classname_last_t1": rows1[-1]}
        del V1h, T1h
        gc.collect()

    q = os.path.join(RESULT_DIR, "pred_guard.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")


if __name__ == "__main__":
    main()
