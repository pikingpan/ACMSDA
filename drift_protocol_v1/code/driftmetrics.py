"""
driftmetrics.py
===============
规范不变（gauge-invariant）的跨模态语义漂移度量。

设计要点见 notes/02_漂移量化统一形式化与度量选型.md：

* 朴素做法（在变化中的编码器输出上直接算 MMD / Wasserstein）会混入
  与语义无关的重参数化分量（旋转、尺度、平移），并**系统性高估**漂移。
* 本文主度量在**固定锚点集**上计算**跨模态相似度剖面**，只依赖嵌入之间的
  内积，因此对正交变换完全不变、对正尺度只差一个秩归一化。

纯 numpy / scipy，不依赖 torch。传入 torch 张量时请先 `.detach().cpu().numpy()`。

参考
----
* Liang et al., "Mind the Gap: Understanding the Modality Gap in Multi-modal
  Contrastive Representation Learning", NeurIPS 2022.  arXiv:2203.02053
* Mager et al., "On the modality gap and the contrastive loss in multi-modal
  representation learning", 2026.  arXiv:2607.10698
* Kornblith et al., "Similarity of Neural Network Representations Revisited"
  (CKA), ICML 2019.  arXiv:1905.00414
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

EPS = 1e-12

__all__ = [
    "l2norm",
    "cosine_profile",
    "rank_normalize",
    "double_center",
    "profile_drift",
    "cross_modal_drift",
    "within_modal_drift",
    "alignment_drift",
    "cka_linear",
    "cka_rbf",
    "procrustes_align",
    "procrustes_drift",
    "mmd_rbf",
    "joint_embedding",
    "median_heuristic_sigma",
    "cross_modal_assignment",
    "retrieval_stability",
    "self_retrieval_accuracy",
    "true_partner_rank",
    "effective_rank",
    "is_degenerate",
]


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def l2norm(X: np.ndarray, axis: int = -1) -> np.ndarray:
    """按 axis 做 L2 归一化。"""
    X = np.asarray(X, dtype=float)
    return X / (np.linalg.norm(X, axis=axis, keepdims=True) + EPS)


def cosine_profile(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """跨模态相似度剖面 C[i, j] = cos(f^X(x_i), f^Y(y_j))。"""
    return l2norm(X) @ l2norm(Y).T


def rank_normalize(C: np.ndarray) -> np.ndarray:
    """平均秩归一化到 [0, 1]。

    目的：消除 sim() 的任意单调重标定（例如余弦 vs 负距离 vs 温度缩放后的
    logits），使度量在序数尺度上可比。并列值取平均秩。
    """
    C = np.asarray(C, dtype=float)
    flat = C.ravel()
    if flat.size < 2:
        return np.zeros_like(C)
    r = rankdata(flat, method="average")
    return ((r - 1.0) / (flat.size - 1.0)).reshape(C.shape)


def double_center(C: np.ndarray) -> np.ndarray:
    """双中心化：C - rowmean - colmean + grandmean。

    用于把"条件耦合结构"从两个模态各自的边际变化中分离出来，
    使 alignment_drift 与 within_modal_drift 解耦。
    """
    C = np.asarray(C, dtype=float)
    return C - C.mean(axis=1, keepdims=True) - C.mean(axis=0, keepdims=True) + C.mean()


def profile_drift(
    C_t: np.ndarray,
    C_tp: np.ndarray,
    rank: bool = True,
    center: bool = False,
) -> float:
    """两个剖面矩阵之间的漂移：L1 平均绝对差。

    rank=True   时先做秩归一化（消除相似度的单调重标定）
    center=True 时先做双中心化（分离条件耦合与边际）
    """
    A = np.asarray(C_t, dtype=float)
    B = np.asarray(C_tp, dtype=float)
    if A.shape != B.shape:
        raise ValueError(f"剖面形状不一致: {A.shape} vs {B.shape}")
    if center:
        A, B = double_center(A), double_center(B)
    if rank:
        A, B = rank_normalize(A), rank_normalize(B)
    return float(np.abs(A - B).mean())


# --------------------------------------------------------------------------
# 主度量：三个分量
# --------------------------------------------------------------------------
def cross_modal_drift(
    X_t: np.ndarray, Y_t: np.ndarray, X_tp: np.ndarray, Y_tp: np.ndarray, **kw
) -> float:
    """D_align：跨模态耦合漂移（在固定锚点上）。"""
    return profile_drift(cosine_profile(X_t, Y_t), cosine_profile(X_tp, Y_tp), **kw)


def within_modal_drift(
    Z_t: np.ndarray, Z_tp: np.ndarray, **kw
) -> float:
    """D_repr：单模态表征几何漂移（在固定锚点上）。

    对同一模态的嵌入 Z_t（t 时刻）与 Z_tp（t' 时刻）比较自相似剖面。
    对正交变换严格不变，故可安全用于"编码器自己变了多少"。
    """
    return profile_drift(cosine_profile(Z_t, Z_t), cosine_profile(Z_tp, Z_tp), **kw)


def alignment_drift(
    X_t: np.ndarray, Y_t: np.ndarray, X_tp: np.ndarray, Y_tp: np.ndarray, **kw
) -> float:
    """D_align 的双中心化版本：只反映条件耦合结构的变化。"""
    kw = {**kw, "center": True}
    return cross_modal_drift(X_t, Y_t, X_tp, Y_tp, **kw)


# --------------------------------------------------------------------------
# 对照方法
# --------------------------------------------------------------------------
def _center_cols(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return X - X.mean(axis=0, keepdims=True)


def cka_linear(X: np.ndarray, Y: np.ndarray) -> float:
    """线性 CKA。对正交变换与各向同性尺度不变。"""
    Xc, Yc = _center_cols(X), _center_cols(Y)
    xty = np.linalg.norm(Xc.T @ Yc) ** 2
    xtx = np.linalg.norm(Xc.T @ Xc)
    yty = np.linalg.norm(Yc.T @ Yc)
    return float(xty / (xtx * yty + EPS))


def _rbf(A: np.ndarray, B: np.ndarray, sigma: float) -> np.ndarray:
    d2 = (
        (A * A).sum(1)[:, None]
        + (B * B).sum(1)[None, :]
        - 2.0 * A @ B.T
    )
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-d2 / (2.0 * sigma * sigma))


def cka_rbf(X: np.ndarray, Y: np.ndarray, sigma: float | None = None) -> float:
    """RBF 核 CKA。sigma 缺省用中位数启发式。"""
    Xc, Yc = _center_cols(X), _center_cols(Y)
    if sigma is None:
        sigma = median_heuristic_sigma(np.vstack([Xc, Yc]))
    K, L = _rbf(Xc, Xc, sigma), _rbf(Yc, Yc, sigma)
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    Kc, Lc = H @ K @ H, H @ L @ H
    hsic = float((Kc * Lc).sum())
    denom = np.linalg.norm(Kc) * np.linalg.norm(Lc) + EPS
    return float(hsic / denom)


def procrustes_align(
    X: np.ndarray, Y: np.ndarray, scale: bool = True
) -> tuple[float, np.ndarray]:
    """求解 min_{s>0, Q^T Q = I} ||X - s * Y Q||_F。

    返回 (s, Q)，使得 X ≈ s * Y @ Q。用于把两个坐标系对齐后再比较，
    是"显式求规范变换"路线的代表。
    """
    Xc, Yc = _center_cols(X), _center_cols(Y)
    M = Yc.T @ Xc
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    Q = U @ Vt
    if scale:
        s = float(S.sum() / (np.linalg.norm(Yc) ** 2 + EPS))
    else:
        s = 1.0
    return s, Q


def procrustes_drift(X: np.ndarray, Y: np.ndarray, scale: bool = True) -> float:
    """Procrustes 对齐后的相对残差（连续值，规范不变）。"""
    Xc, Yc = _center_cols(X), _center_cols(Y)
    s, Q = procrustes_align(X, Y, scale=scale)
    return float(
        np.linalg.norm(Xc - s * (Yc @ Q)) / (np.linalg.norm(Xc) + EPS)
    )


def median_heuristic_sigma(X: np.ndarray, max_n: int = 500) -> float:
    """MMD 的 RBF 带宽：成对平方距离的中位数。"""
    X = np.asarray(X, dtype=float)
    if X.shape[0] > max_n:
        idx = np.random.default_rng(0).choice(X.shape[0], max_n, replace=False)
        X = X[idx]
    d2 = ((X * X).sum(1)[:, None] + (X * X).sum(1)[None, :] - 2.0 * X @ X.T)
    np.maximum(d2, 0.0, out=d2)
    iu = np.triu_indices_from(d2, k=1)
    med = float(np.median(d2[iu])) if iu[0].size else 1.0
    return float(np.sqrt(max(med, EPS) / 2.0))


def mmd_rbf(X: np.ndarray, Y: np.ndarray, sigma: float | None = None) -> float:
    """有偏 MMD^2（RBF 核）。这是"朴素做法"的代表。"""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if sigma is None:
        sigma = median_heuristic_sigma(np.vstack([X, Y]))
    return float(
        _rbf(X, X, sigma).mean()
        + _rbf(Y, Y, sigma).mean()
        - 2.0 * _rbf(X, Y, sigma).mean()
    )


def joint_embedding(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """把两个模态的嵌入按锚点拼接 —— 开题稿朴素做法所比较的对象。"""
    return np.hstack([np.asarray(X, dtype=float), np.asarray(Y, dtype=float)])


# --------------------------------------------------------------------------
# 跨模态邻域稳定性（CMNC）—— 移植自 PAE (arXiv:2605.07915) 的 GSQ 思想
# --------------------------------------------------------------------------
# PAE 的 GSQ 定义为"池化隐空间中每个样本的最近邻是否与它同类"（1-NN 标签一致率，
# 原文 Eq. 11–14），并明确将其定位为**检索式**的邻域纯度统计量而非类质心紧致度。
#
# 移植到跨模态漂移：把"标签一致"换成"检索分配是否翻转"。
#   * 邻域分配本身对正交变换/尺度严格不变       → 规范不变性天然具备
#   * 翻转比例有直接语义（多少条检索决策变了） → 比 L1 剖面差更可解释
#   * 与 D_CM 互补：D_CM 测"结构变了多少"，CMNC 测"决策变了多少"
#
# PAE 作者同时警告（原文 §B.1 Interpretation）：LPC 必须与语义指标联合解读，
# 因为"过度迟钝的解码器也能给出人为很小的局部感知变化"。同理，**坍缩的编码器
# 会让任何漂移度量趋近 0**。因此下面配套给出两个守卫量：
#   self_retrieval_accuracy —— 充分性守卫（接近 1/n 即为坍缩）
#   effective_rank          —— 表征利用率守卫（PAE 的 eRank，原文 Eq. 15–16）


def cross_modal_assignment(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """跨模态最近邻分配：第 i 个 X 锚点在 Y 锚点集中的 top-1 下标。

    对应 PAE 的 j*(i) = argmax_{j≠i} <f̃_i, f̃_j>（原文 Eq. 13）。
    """
    return np.argmax(cosine_profile(X, Y), axis=1)


def retrieval_stability(
    X_t: np.ndarray, Y_t: np.ndarray, X_tp: np.ndarray, Y_tp: np.ndarray
) -> float:
    """CMNC：两个检查点之间跨模态 top-1 检索分配发生翻转的比例。

    0 = 全部检索决策不变（无漂移）；1 = 全部翻转。
    对"两个模态施加同一正交变换"严格不变。
    """
    a = cross_modal_assignment(X_t, Y_t)
    b = cross_modal_assignment(X_tp, Y_tp)
    return float(np.mean(a != b))


def self_retrieval_accuracy(X: np.ndarray, Y: np.ndarray) -> float:
    """充分性守卫：跨模态 top-1 检索是否命中配对的锚点本身（j*(i) == i）。

    用配对锚点集时，这个值应显著高于随机水平 1/n。
    接近 1/n 说明表征已坍缩 —— 此时任何漂移度量都不可信。
    """
    a = cross_modal_assignment(X, Y)
    return float(np.mean(a == np.arange(len(a))))


def true_partner_rank(X: np.ndarray, Y: np.ndarray) -> float:
    """真配对被检索到的平均排名（1 = 最好）。

    这是 CMNC 的**连续版本**：CMNC 只在 top-1 翻转时跳变，是决策级（离散）量；
    平均排名对较小的结构变化也连续响应，灵敏度更高，且同样规范不变。
    两者配合可区分"漂移已经改变决策"与"漂移尚未改变决策"。
    """
    S = cosine_profile(X, Y)
    order = np.argsort(-S, axis=1)
    pos = np.argsort(order, axis=1)
    idx = np.arange(S.shape[0])
    return float((pos[idx, idx] + 1).mean())


def effective_rank(Z: np.ndarray) -> float:
    """eRank：熵有效秩 / 通道数（PAE 原文 Eq. 15–16）。

    衡量表征是否均匀利用了通道容量。值很小时说明信息集中在少数方向上，
    是表征退化的廉价诊断量。
    """
    Z = np.asarray(Z, dtype=float)
    Z = Z - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Z, compute_uv=False)
    p = s / (s.sum() + EPS)
    return float(np.exp(-(p * np.log(p + EPS)).sum()) / Z.shape[1])


def is_degenerate(X: np.ndarray, Y: np.ndarray, factor: float = 3.0) -> bool:
    """坍缩守卫：自检索准确率是否低于随机水平的 factor 倍。"""
    n = len(np.asarray(X))
    return self_retrieval_accuracy(X, Y) < factor / max(n, 1)
