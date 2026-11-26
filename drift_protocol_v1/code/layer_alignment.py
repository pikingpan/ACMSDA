"""
layer_alignment.py
==================
逐层跨模态对齐的**良定义**化：标准化 → (可选) PCA → 正则化线性 CCA。

问题
----
CLIP 的视觉塔与文本塔隐层维度不同（ViT-B/32：768 vs 512），
**中间层根本不在同一空间**，跨模态余弦相似度无定义。
直接套用模型的最终读出头会导致 0–10 层对齐读数全为 0（见 `layerwise_drift.py` 的自检），
层定位因此退化。

做法
----
在**参考检查点** t0 上，对每一层拟合一条三阶段线性映射：

    X  --标准化-->  --PCA(可选)-->  --CCA-->  P^T 空间
    Y  --标准化-->  --PCA(可选)-->  --CCA-->  Q^T 空间

    max_{P,Q}  corr( X P , Y Q )   s.t.  P^T Σ_XX P = I,  Q^T Σ_YY Q = I

得到该层的共享基 (P, Q)。然后把**所有**检查点都投到这同一组映射上。

这与"固定锚点集"是同一条原则：**要测变化，必须先固定参考系。**
若每层各自重拟合 CCA，测到的是"各自最优对齐后的残差"，不是漂移。

三个阶段的统计量（标准化均值/方差、PCA 载荷、CCA 基）**全部只在 t0 上估计一次并冻结**，
`transform` 绝不使用待变换数据自身的统计量——否则跨检查点不可比。

为什么要标准化
--------------
ridge 对所有维度施加同等惩罚，而神经网络隐层各维尺度差异极大
（少数"流氓维度"方差可高出几个量级）。不标准化时岭惩罚实际上只作用在
小尺度维度上，等价于一个不可控、且随检查点漂移的先验。

为什么常常需要 PCA
------------------
ViT-B/32 视觉塔隐层 768 维，配对样本可能只有几百条。``d > n`` 时样本协方差秩亏，
即使加岭，典型相关估计的方差也很大。先 PCA 到 ``n_pca`` 维再做 CCA 是
神经数据上的标准做法，且不改变"线性投影"这一方法论定位。

性质
----
* CCA 对各自变量的**可逆线性变换**不变，故 (P,Q) 的选取不受坐标规范影响；
* 基一旦在 t0 固定，后续所有检查点用同一映射 → 跨检查点可比；
* 中间层因此获得良定义的跨模态剖面，层定位得以进行。
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

from driftmetrics import cosine_profile, profile_drift

EPS = 1e-12


# --------------------------------------------------------------------------
# 正则化线性 CCA
# --------------------------------------------------------------------------


class LinearCCA:
    """标准化 → (可选) PCA → 正则化线性 CCA，三个阶段复用同一套拟合/变换逻辑。

    参数
    ----
    n_components : 保留的典型变量个数 k
    ridge        : 正则强度，按样本量缩放（``ridge * n`` 加到协方差对角上）。
                   标准化后协方差对角 ≈ n，故 ``ridge`` 可直接读作
                   "注入的方差占比"。``d > n`` 时**必须为正**，否则协方差奇异。
    standardize  : 是否逐维 z-score
    n_pca        : 若给定，先做 PCA 降到该维数，再 CCA
    """

    def __init__(self, n_components: int = 32, ridge: float = 1e-2,
                 standardize: bool = True, n_pca: int | None = None):
        self.n_components = n_components
        self.ridge = ridge
        self.standardize = standardize
        self.n_pca = n_pca
        # 结果
        self.P: np.ndarray | None = None        # 视觉侧最终投影
        self.Q: np.ndarray | None = None        # 文本侧最终投影
        self.rho: np.ndarray | None = None      # 典型相关系数
        self.ctr_x = self.ctr_y = None          # CCA 输入空间的中心
        self.mu_x = self.mu_y = None            # 标准化均值
        self.sd_x = self.sd_y = None            # 标准化标准差
        self.pca_mu_x = self.pca_mu_y = None    # PCA 中心
        self.W_x = self.W_y = None              # PCA 载荷
        self.explained_x = self.explained_y = None   # PCA 保留方差比

    # ---- 阶段一：标准化 --------------------------------------------------
    def _standardize(self, Z: np.ndarray, tower: str, fitting: bool) -> np.ndarray:
        if not self.standardize:
            return Z
        if fitting:
            mu = Z.mean(axis=0, keepdims=True)
            sd = Z.std(axis=0, keepdims=True)
            sd = np.where(sd < EPS, 1.0, sd)     # 常数列不放大
            setattr(self, f"mu_{tower}", mu)
            setattr(self, f"sd_{tower}", sd)
        return (Z - getattr(self, f"mu_{tower}")) / getattr(self, f"sd_{tower}")

    # ---- 阶段二：PCA（可选）---------------------------------------------
    def _pca(self, Z: np.ndarray, tower: str, fitting: bool) -> np.ndarray:
        if self.n_pca is None:
            return Z
        if fitting:
            m = Z.mean(axis=0, keepdims=True)
            Zc = Z - m
            # 经济 SVD：Zc = U S V^T，主方向在 V 的行上
            _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
            k = int(min(self.n_pca, Vt.shape[0], max(Z.shape[0] - 1, 1)))
            setattr(self, f"pca_mu_{tower}", m)
            setattr(self, f"W_{tower}", Vt[:k].T)
            var = S**2
            setattr(self, f"explained_{tower}",
                    float(var[:k].sum() / max(var.sum(), EPS)))
        Zc = Z - getattr(self, f"pca_mu_{tower}")
        return Zc @ getattr(self, f"W_{tower}")

    def _forward(self, Z: np.ndarray, tower: str, fitting: bool) -> np.ndarray:
        Z = np.asarray(Z, dtype=float)
        Z = self._standardize(Z, tower, fitting)
        return self._pca(Z, tower, fitting)

    # ---- 拟合 -----------------------------------------------------------
    def fit(self, X: np.ndarray, Y: np.ndarray) -> "LinearCCA":
        Zx = self._forward(X, "x", fitting=True)
        Zy = self._forward(Y, "y", fitting=True)
        n, dx = Zx.shape
        dy = Zy.shape[1]

        self.ctr_x = Zx.mean(axis=0, keepdims=True)
        self.ctr_y = Zy.mean(axis=0, keepdims=True)
        Xc = Zx - self.ctr_x
        Yc = Zy - self.ctr_y

        lam = self.ridge * max(n, 1)
        Txx = Xc.T @ Xc + lam * np.eye(dx)
        Tyy = Yc.T @ Yc + lam * np.eye(dy)

        # Cholesky：Txx = Rx Rx^T（lower）
        Rx = np.linalg.cholesky(Txx)
        Ry = np.linalg.cholesky(Tyy)

        # 白化视图：A = Xc Rx^{-T}，使 A^T A ≈ I
        A = solve_triangular(Rx, Xc.T, lower=True).T
        B = solve_triangular(Ry, Yc.T, lower=True).T

        U, s, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
        k = int(min(self.n_components, s.size))

        # 典型变量 = A U[:, :k] = Xc (Rx^{-T} U[:, :k])
        self.P = np.linalg.solve(Rx.T, U[:, :k])
        self.Q = np.linalg.solve(Ry.T, Vt[:k].T)
        self.rho = s[:k]
        return self

    # ---- 变换 -----------------------------------------------------------
    def transform(self, X: np.ndarray | None = None, Y: np.ndarray | None = None):
        """投到共享基。

        **只用 fit 时冻结的统计量**，绝不用待变换数据自身的统计量——
        否则跨检查点不可比，测到的将是"各自归一化后的残差"而非漂移。
        """
        out = []
        for Z, tower, P, ctr in ((X, "x", self.P, self.ctr_x),
                                 (Y, "y", self.Q, self.ctr_y)):
            if Z is None:
                continue
            out.append((self._forward(Z, tower, fitting=False) - ctr) @ P)
        return out[0] if len(out) == 1 else tuple(out)

    # ---- 诊断 -----------------------------------------------------------
    def diagnostics(self) -> dict:
        return {
            "dim_out": None if self.P is None else int(self.P.shape[1]),
            "ridge": self.ridge,
            "n_pca": self.n_pca,
            "standardize": self.standardize,
            "explained_x": self.explained_x,
            "explained_y": self.explained_y,
            "rho_top8": None if self.rho is None else float(np.mean(self.rho[:8])),
        }


# --------------------------------------------------------------------------
# 逐层对齐器
# --------------------------------------------------------------------------


def fit_layer_aligners(
    snap_ref: dict[int, tuple[np.ndarray, np.ndarray]],
    n_components: int = 64,
    ridge: float = 10.0,
    standardize: bool = True,
    n_pca: int | None = None,
    verbose: bool = True,
) -> dict[int, LinearCCA]:
    """在**参考检查点**上为每一层拟合对齐映射。

    默认 ``ridge=10`` 不是随手取的：在 CLIP ViT-B/32 + COCO Karpathy test
    （n_fit=500，视觉 768 维 / 文本 512 维）上，``ridge=1e-2`` 时
    ``d > n`` 导致协方差秩亏、CCA 制造出无信息的近完美典型方向，
    末层检索准确率仅 0.260，且层 0 的典型相关虚高到 0.991
    （配对打乱后仍有 0.990）。``ridge=10`` 把末层准确率提到 0.376，
    并把层 0 的超额典型相关压到 0.070。
    """
    aligners: dict[int, LinearCCA] = {}
    for l, (X, Y) in snap_ref.items():
        aligners[l] = LinearCCA(
            n_components=n_components, ridge=ridge,
            standardize=standardize, n_pca=n_pca,
        ).fit(X, Y)
    if verbose:
        print(f"[CCA] 已在参考检查点上为 {len(aligners)} 层拟合共享基"
              f"（k={n_components}, ridge={ridge}, "
              f"standardize={standardize}, n_pca={n_pca}）")
    return aligners


def projected_layerwise(
    snap: dict[int, tuple[np.ndarray, np.ndarray]],
    aligners: dict[int, LinearCCA],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """把快照投到参考基上（不改变层号语义）。"""
    return {
        l: (X, Y) if aligners.get(l) is None else aligners[l].transform(X=X, Y=Y)
        for l, (X, Y) in snap.items()
    }


# --------------------------------------------------------------------------
# 评测：零样本准确率与标准检索指标
# --------------------------------------------------------------------------


def zeroshot_accuracy(
    X: np.ndarray, Y: np.ndarray, labels: np.ndarray,
    text_labels: np.ndarray | None = None,
) -> float:
    """零样本分类准确率：每张图检索到的 top-1 文本，其类别是否与图像类别一致。

    当多条文本共享同一类别时（如 40 种"颜色+形状"组合），用 ``text_labels``
    给出每条文本的类别，避免"配对唯一性"假设。
    对真实锚点集（图文一一配对），不传 ``text_labels`` 即退化为 top-1 配对命中率。
    """
    S = cosine_profile(X, Y)                      # (n_img, n_txt)
    top = np.argmax(S, axis=1)
    if text_labels is None:
        return float(np.mean(top == np.arange(len(X))))
    return float(np.mean(text_labels[top] == labels))


def retrieval_metrics(X: np.ndarray, Y: np.ndarray, ks=(1, 5, 10)) -> dict:
    """标准跨模态检索指标（图文一一配对时用）。

    返回 ``i2t_R@k``、``t2i_R@k``、``i2t_medR``、``t2i_medR``。
    ``R@k`` 定义为"正确配对落在前 k 名"，并列时按名次计（不做 tie-break 插值）。
    """
    S = cosine_profile(X, Y)
    n = S.shape[0]
    assert S.shape[1] == n, "retrieval_metrics 需要图文一一配对"
    out: dict[str, float] = {}
    for name, M in (("i2t", S), ("t2i", S.T)):
        order = np.argsort(-M, axis=1, kind="stable")
        rank = np.empty(n, dtype=int)
        for i in range(n):
            rank[i] = int(np.where(order[i] == i)[0][0]) + 1     # 1-based
        for k in ks:
            out[f"{name}_R@{k}"] = float(np.mean(rank <= k))
        out[f"{name}_medR"] = float(np.median(rank))
    return out


def cca_canonical_correlation_mean(aligner: LinearCCA, top: int = 8) -> float:
    """前若干个典型相关系数的均值——该层线性共享结构的强度。"""
    return float(np.mean(aligner.rho[:top]))


# --------------------------------------------------------------------------
# 漂移：在固定参考基上度量
# --------------------------------------------------------------------------


def layerwise_cca_drift(
    snap_a: dict[int, tuple[np.ndarray, np.ndarray]],
    snap_b: dict[int, tuple[np.ndarray, np.ndarray]],
    aligners: dict[int, LinearCCA],
) -> np.ndarray:
    """逐层跨模态漂移——**两个快照都投到同一参考基后再比剖面**。

    若各层各自重拟合 CCA，测到的是"各自最优对齐后的残差"，
    无法反映漂移。故必须共用参考基。
    """
    layers = sorted(snap_a)
    proj_a = projected_layerwise(snap_a, aligners)
    proj_b = projected_layerwise(snap_b, aligners)
    return np.array([
        profile_drift(cosine_profile(*proj_a[l]), cosine_profile(*proj_b[l]))
        for l in layers
    ])


def _cca_kw(n_components, ridge, standardize, n_pca):
    return dict(n_components=n_components, ridge=ridge,
                standardize=standardize, n_pca=n_pca)


def canonical_spectrum(snap: dict[int, tuple[np.ndarray, np.ndarray]],
                       n_components: int = 64, ridge: float = 10.0,
                       standardize: bool = True, n_pca: int | None = None,
                       aligners: dict[int, "LinearCCA"] | None = None) -> dict[int, np.ndarray]:
    """逐层典型相关谱 {层号: rho}。

    **不要直接使用这些值作为"对齐强度"**：见
    ``canonical_spectrum_permutation_baseline``。
    """
    kw = _cca_kw(n_components, ridge, standardize, n_pca)
    out = {}
    for l in sorted(snap):
        a = None if aligners is None else aligners.get(l)
        out[l] = (a or LinearCCA(**kw).fit(*snap[l])).rho
    return out


def canonical_spectrum_permutation_baseline(
    snap: dict[int, tuple[np.ndarray, np.ndarray]],
    n_perm: int = 3, seed: int = 0,
    n_components: int = 64, ridge: float = 10.0,
    standardize: bool = True, n_pca: int | None = None,
) -> dict[int, np.ndarray]:
    """逐层**配对打乱**后的典型相关谱——拟合容量地板。

    为什么这是必需的
    ----------------
    典型相关的原始值在 ``n < d`` 时被拟合容量严重污染。
    实测（CLIP ViT-B/32，COCO Karpathy test，n_fit=500，
    视觉 768 维 / 文本 512 维，ridge=10）：

      * 层 0：真实 rho_1 = 0.394，**配对完全打乱后仍有 0.324**；
      * 逐层打乱基线几乎恒为 0.317，而真实值由 0.394 升到 0.723。
      * 在更弱的正则（ridge=0.01）下，层 0 的真实与打乱值都是 **0.99**。

    也就是说原始 rho 里混着一个与层无关、与跨模态对应关系无关的常数地板，
    不报基线的 rho 无法解释，更不能当作对齐强度或漂移读数。
    **超额谱（真实 − 基线）才是可解释量**，其随深度的 Spearman 相关达 +0.92。
    """
    rng = np.random.default_rng(seed)
    kw = _cca_kw(n_components, ridge, standardize, n_pca)
    acc: dict[int, list] = {l: [] for l in snap}
    for _ in range(max(1, n_perm)):
        for l in sorted(snap):
            X, Y = snap[l]
            Ys = Y[rng.permutation(len(Y))]
            acc[l].append(LinearCCA(**kw).fit(X, Ys).rho)
    return {l: np.mean(v, axis=0) for l, v in acc.items()}


def excess_canonical_spectrum(snap, n_perm: int = 3, seed: int = 0, **kw):
    """超额典型相关谱 = 真实谱 − 打乱基线谱。这是可解释的对齐强度刻画。"""
    real = canonical_spectrum(snap, **kw)
    base = canonical_spectrum_permutation_baseline(snap, n_perm=n_perm, seed=seed, **kw)
    return {l: real[l] - base[l] for l in real}


def layerwise_canonical_spectrum_drift(
    snap_a: dict[int, tuple[np.ndarray, np.ndarray]],
    snap_b: dict[int, tuple[np.ndarray, np.ndarray]],
    baseline_a: dict[int, np.ndarray] | None = None,
    baseline_b: dict[int, np.ndarray] | None = None,
    n_components: int = 64,
    ridge: float = 10.0,
    standardize: bool = True,
    n_pca: int | None = None,
) -> np.ndarray:
    """典型相关**谱**的变化——另一条漂移通道（各层各自重拟合）。

    与 ``layerwise_cca_drift``（冻结基下的剖面变化）互补：
    前者看"线性共享结构的强度"，后者看"跨模态几何的形状"。
    该量对各自模态的可逆线性变换不变，故对坐标规范免疫。

    .. warning::
       **必须传 baseline_a / baseline_b**（用
       ``canonical_spectrum_permutation_baseline`` 在同一批数据上算），
       否则返回值被 ``n < d`` 的拟合容量污染。实测该地板在
       ridge=10 时约为 0.32，在 ridge=0.01 时高达 0.99，
       且**与层无关**——不扣基线时，这个常数地板会主导读数，
       把"结构变强"与"容量不变"混在一起。未传基线时会打印警告。
    """
    kw = _cca_kw(n_components, ridge, standardize, n_pca)
    if baseline_a is None or baseline_b is None:
        print("[warn] layerwise_canonical_spectrum_drift 未提供配对打乱基线："
              "返回值含与层无关的拟合容量地板，不可直接解释。\n"
              "       请用 canonical_spectrum_permutation_baseline 计算后再传入。")
    out = []
    for l in sorted(snap_a):
        ra = LinearCCA(**kw).fit(*snap_a[l]).rho
        rb = LinearCCA(**kw).fit(*snap_b[l]).rho
        if baseline_a is not None:
            ra = ra - baseline_a[l][:ra.size]
        if baseline_b is not None:
            rb = rb - baseline_b[l][:rb.size]
        m = min(ra.size, rb.size)
        out.append(float(np.linalg.norm(ra[:m] - rb[:m]) / np.sqrt(m)))
    return np.array(out)
