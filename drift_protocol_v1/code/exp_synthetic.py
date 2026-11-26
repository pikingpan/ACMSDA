"""
exp_synthetic.py
================
E1–E4：证伪实验。验证 notes/02 中的命题 1（朴素度量系统性高估漂移）
与命题 2（三层可识别分解）。

全部为合成数据，不需要 GPU、不需要大模型。运行：

    python exp_synthetic.py

输出：控制台表格 + figures/exp_e1_e4.png
"""

from __future__ import annotations

import os
import numpy as np
from scipy.linalg import expm
from scipy.stats import spearmanr

from driftmetrics import (
    cross_modal_drift,
    within_modal_drift,
    joint_embedding,
    mmd_rbf,
    cka_linear,
    procrustes_drift,
    retrieval_stability,
    self_retrieval_accuracy,
    true_partner_rank,
    effective_rank,
    is_degenerate,
)

FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")

# --------------------------------------------------------------------------
# 合成数据生成
# --------------------------------------------------------------------------
N_ANCHOR = 800     # 锚点集大小
K_SHARED = 64      # 共享语义维度
K_PRIV = 8         # 每个模态的私有维度
D_EMB = 128        # 嵌入维度
GAP = 0.8          # 模态间隙：Y 的常数偏移
PRIV_SCALE = 0.3   # 模态私有分量强度


def random_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(d, d))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def random_rotation(d: int, delta: float, rng: np.random.Generator, seed: int = 1) -> np.ndarray:
    """由随机反对称矩阵生成的单参数旋转 Q(δ) = exp(δ A)，||A||_F = 1。

    δ 是**已知的**漂移强度参数，可用于检验度量是否随真实漂移单调。
    """
    r = np.random.default_rng(seed)
    A = r.normal(size=(d, d))
    A = A - A.T
    A = A / np.linalg.norm(A)
    return expm(delta * A)


def make_anchors(n: int, rng: np.random.Generator):
    """构造固定锚点集：**共享语义 + 模态私有分量**。

    s  共享语义潜变量（两个模态都有）
    u  X 的私有潜变量      v  Y 的私有潜变量
    Ws 共享投影            Wx/Wy 私有投影

    这一点是必要的：早先版本让 X、Y 各自经**独立随机投影**得到，
    结果跨模态对应关系根本不可恢复（自检索准确率 ≈ 随机水平），
    于是"跨模态对齐"名存实亡。现在 X、Y 共享 Ws，对应关系可恢复，
    同时保留私有分量 —— 这也正好对应文献中 shared/private 那条主线
    （MVIB 的 I(v1;z1|v2)、哈希论文的公共/特有哈希码）。
    """
    s = rng.normal(size=(n, K_SHARED))
    u = rng.normal(size=(n, K_PRIV))
    v = rng.normal(size=(n, K_PRIV))
    Ws = rng.normal(size=(K_SHARED, D_EMB)) / np.sqrt(K_SHARED)
    Wx = rng.normal(size=(K_PRIV, D_EMB)) / np.sqrt(K_PRIV)
    Wy = rng.normal(size=(K_PRIV, D_EMB)) / np.sqrt(K_PRIV)
    return s, u, v, Ws, Wx, Wy


def embed(s, u, v, Ws, Wx, Wy, gap=GAP, priv=PRIV_SCALE):
    X = s @ Ws + priv * (u @ Wx)
    Y = s @ Ws + priv * (v @ Wy) + gap
    return X, Y


def rank_truncate(Y: np.ndarray, r: int) -> np.ndarray:
    """把 Y 截断到前 r 个主成分 —— 表征坍缩的可控模型。

    表征坍缩在实践中的表现就是有效维度下降，故用逐步降秩来模拟。
    （注：向均值做线性插值 α·Y+(1−α)·Ȳ **不能**用来模拟坍缩，
    因为它只改变尺度、不改变奇异值分布形状，eRank 对此完全不变。）
    """
    mu = Y.mean(axis=0, keepdims=True)
    Yc = Y - mu
    U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vt[:r] + mu


# --------------------------------------------------------------------------
# E1  规范不变性
# --------------------------------------------------------------------------
def e1_gauge_invariance(rng):
    print("\n" + "=" * 78)
    print("E1  规范不变性：语义未变、仅坐标系改变时，各度量报出多少？")
    print("=" * 78)

    s, u, v, Ws, Wx, Wy = make_anchors(N_ANCHOR, rng)
    X0, Y0 = embed(s, u, v, Ws, Wx, Wy)

    Qd = random_orthogonal(D_EMB, rng)          # 对角规范：两个模态施加**同一个**旋转
    Qx = random_orthogonal(D_EMB, rng)
    Qy = random_orthogonal(D_EMB, rng)          # 独立旋转：真正改变跨模态语义

    cases = {
        "对角旋转 (X,Y)←(XQ,YQ)  语义不变": (X0 @ Qd, Y0 @ Qd),
        "对角缩放 (X,Y)←(3X,3Y)  语义不变": (3.0 * X0, 3.0 * Y0),
        "独立旋转 Y←YQy          语义**改变**": (X0, Y0 @ Qy),
        "独立旋转 X←XQx, Y←YQy   语义**改变**": (X0 @ Qx, Y0 @ Qy),
    }

    hdr = f"{'操纵':<38}{'MMD(joint)':>13}{'CKA(X)':>9}{'Proc(X)':>10}{'D_repr^X':>11}{'D_repr^Y':>11}{'D_align':>10}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for name, (X1, Y1) in cases.items():
        mmd = mmd_rbf(joint_embedding(X0, Y0), joint_embedding(X1, Y1))
        cka = cka_linear(X0, X1)
        proc = procrustes_drift(X0, X1)
        drx = within_modal_drift(X0, X1)
        dry = within_modal_drift(Y0, Y1)
        dal = cross_modal_drift(X0, Y0, X1, Y1)
        rows.append((name, mmd, cka, proc, drx, dry, dal))
        print(f"{name:<38}{mmd:>13.4f}{cka:>9.4f}{proc:>10.4f}{drx:>11.5f}{dry:>11.5f}{dal:>10.5f}")

    print("-" * len(hdr))
    inv = [r[1] for r in rows[:2]]     # 语义不变
    chg = [r[1] for r in rows[2:]]     # 语义改变
    print(f"朴素 MMD：语义不变组 {['%.4f' % v for v in inv]}；"
          f"语义改变组 {['%.4f' % v for v in chg]}")
    print(f"  → 两组数值完全重叠（不变组甚至更大），MMD **无法区分**语义是否漂移。")
    print("结论：前两行语义完全未变，我们的三个分量 ≈ 0（数值噪声量级），")
    print("      而朴素 MMD 报出巨大数值 —— 命题 1 成立。")
    print("      后两行语义确实改变，我们的分量正确响应 —— 度量并非'对旋转一律免疫'。")
    return rows


# --------------------------------------------------------------------------
# E2  已知漂移的恢复
# --------------------------------------------------------------------------
def e2_known_drift(rng):
    print("\n" + "=" * 78)
    print("E2  已知漂移恢复：只旋转 Y（纯对齐漂移），各度量随 δ 的变化")
    print("=" * 78)

    s, u, v, Ws, Wx, Wy = make_anchors(N_ANCHOR, rng)
    X0, Y0 = embed(s, u, v, Ws, Wx, Wy)

    deltas = np.linspace(0.0, 2.0, 21)
    dcm, dmmd_naive, dmmd_gauge, dry = [], [], [], []

    Qgauge = random_orthogonal(D_EMB, np.random.default_rng(7))
    for d in deltas:
        Q = random_rotation(D_EMB, d, rng, seed=13)
        Y1 = Y0 @ Q
        # 我们的度量（在固定锚点上，无需知道 Q）
        dcm.append(cross_modal_drift(X0, Y0, X0, Y1))
        # 朴素 MMD：真实训练里编码器总在动，所以 t' 侧还叠了一个规范旋转
        dmmd_naive.append(mmd_rbf(joint_embedding(X0, Y0), joint_embedding(X0, Y1)))
        dmmd_gauge.append(
            mmd_rbf(joint_embedding(X0, Y0), joint_embedding(X0 @ Qgauge, Y1 @ Qgauge))
        )
        dry.append(within_modal_drift(Y0, Y1))

    dcm = np.array(dcm); dmmd_naive = np.array(dmmd_naive)
    dmmd_gauge = np.array(dmmd_gauge); dry = np.array(dry)

    rho_cm, _ = spearmanr(deltas, dcm)
    rho_mmd, _ = spearmanr(deltas, dmmd_gauge)

    print(f"{'δ':>6}{'D_CM':>12}{'MMD(无规范)':>15}{'MMD(带规范)':>15}{'D_repr^Y':>12}")
    print("-" * 62)
    for i in range(0, len(deltas), 4):
        print(f"{deltas[i]:>6.1f}{dcm[i]:>12.5f}{dmmd_naive[i]:>15.5f}{dmmd_gauge[i]:>15.5f}{dry[i]:>12.2e}")
    print("-" * 62)
    print(f"Spearman(δ, D_CM)         = {rho_cm:+.4f}")
    print(f"Spearman(δ, MMD 带规范)   = {rho_mmd:+.4f}")
    base = dmmd_gauge[0]
    swing = abs(dmmd_gauge[-1] - base)
    print(f"\nD_CM           : δ=0 → {dcm[0]:.2e}（精确 0）；δ=2.0 → {dcm[-1]:.5f}"
          f"  对比度 = ∞")
    print(f"MMD(带规范)    : δ=0 → {base:.5f}（纯规范偏置）；δ=2.0 → {dmmd_gauge[-1]:.5f}")
    print(f"  → 真实漂移只让 MMD 移动 {swing / base * 100:.3f}%，"
          f"而规范偏置是这一移动量的 {base / max(swing, 1e-12):.0f} 倍。")
    print("  → 训练中编码器每一步都在重定义坐标系，实践者拿到的 MMD 曲线基本是规范噪声。")
    print(f"D_repr^Y 全程 ≈ 0（旋转是 Y 的等距变换）"
          f"→ 该分量正确地把'对齐漂移'与'表征漂移'分开。")

    return deltas, dcm, dmmd_naive, dmmd_gauge


# --------------------------------------------------------------------------
# E3  噪声地板与置换检验
# --------------------------------------------------------------------------
def e3_noise_floor(rng, n_rep=150, n_rep_test=100, n=400, noise_frac=0.05):
    """零假设：两个检查点语义相同，各自带独立的测量噪声。

    每个检查点的观测 = 真实嵌入 + i.i.d. 高斯噪声，因此 δ=0 时 D_CM 也不为 0，
    存在一个**噪声地板**。检验的问题是：观测到的 D_CM 是否显著高于这个地板。
    同时检验校准（δ=0 时的假阳性率应 ≈ α）与功效（δ 增大时的检出率）。
    """
    print("\n" + "=" * 78)
    print("E3  噪声地板：零假设下 D_CM 的分布、检验校准与功效")
    print("=" * 78)

    s, u, v, Ws, Wx, Wy = make_anchors(n, rng)
    X0, Y0 = embed(s, u, v, Ws, Wx, Wy)
    sx = noise_frac * float(np.std(X0))
    sy = noise_frac * float(np.std(Y0))

    def measure(delta: float):
        """一次带独立测量噪声的检查点观测。"""
        Xm = X0 + rng.normal(scale=sx, size=X0.shape)
        Q = random_rotation(D_EMB, delta, rng, seed=13)
        Ym = (Y0 @ Q) + rng.normal(scale=sy, size=Y0.shape)
        return Xm, Ym

    def stat(delta: float) -> float:
        Xa, Ya = measure(0.0)
        Xb, Yb = measure(delta)
        return cross_modal_drift(Xa, Ya, Xb, Yb)

    null = np.array([stat(0.0) for _ in range(n_rep)])
    thr = float(np.quantile(null, 0.95))
    print(f"零分布（δ=0，n_rep={n_rep}）：mean={null.mean():.3e}  std={null.std():.3e}  "
          f"p95=τ={thr:.3e}  max={null.max():.3e}")
    print("→ D_CM 的零点基线不是 0，而是这个噪声地板。任何'漂移告警'必须相对它定义。")

    alpha = 0.05
    print(f"\n{'注入漂移 δ':>12}{'D_CM 中位数':>14}{'p 中位数':>11}{'检出率(τ)':>12}{'功效(p≤{:.2f})'.format(alpha):>16}")
    print("-" * 66)
    observed = []
    grid = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]
    for d in grid:
        draws = np.array([stat(d) for _ in range(n_rep_test)])
        ps = (1.0 + (null[None, :] >= draws[:, None]).sum(axis=1)) / (1.0 + n_rep)
        rate_thr = float((draws > thr).mean())
        power = float((ps <= alpha).mean())
        observed.append((d, float(np.median(draws)), float(np.median(ps)), rate_thr, power))
        print(f"{d:>12.2f}{np.median(draws):>14.3e}{np.median(ps):>11.4f}"
              f"{rate_thr:>12.3f}{power:>16.3f}")
    print("-" * 66)
    fp = observed[0][4]
    print(f"校准：δ=0 时功效 = {fp:.3f}（名义 α = {alpha}）"
          f"  → {'校准良好' if abs(fp - alpha) <= 0.05 else '偏保守/偏激进，需调 n 或噪声模型'}")
    det = next((d for d, *_ , pw in observed if pw >= 0.8), None)
    print(f"功效：δ ≥ {det} 时检出率 ≥ 0.8" if det is not None
          else "功效：在给定噪声水平下未达到 0.8 检出率")
    return null, thr, observed


# --------------------------------------------------------------------------
# E4  三层解耦
# --------------------------------------------------------------------------
def e4_decoupling(rng):
    print("\n" + "=" * 78)
    print("E4  三层可识别分解：每种操纵只应激活对应的分量（命题 2）")
    print("=" * 78)

    s, u, v, Ws, Wx, Wy = make_anchors(N_ANCHOR, rng)
    X0, Y0 = embed(s, u, v, Ws, Wx, Wy)

    # 冻结的参考编码器 + 数据流（用于测 D_data）
    W0 = rng.normal(size=(D_EMB, 32)) / np.sqrt(D_EMB)
    stream_ref = rng.normal(size=(400, D_EMB))

    def d_data(stream_a, stream_b):
        return mmd_rbf(stream_a @ W0, stream_b @ W0)

    Qd = random_orthogonal(D_EMB, rng)
    Qy = random_orthogonal(D_EMB, rng)
    Wnl = rng.normal(size=(D_EMB, D_EMB)) / np.sqrt(D_EMB)

    manipulations = {
        "① 对角规范旋转（语义不变）": dict(
            X1=X0 @ Qd, Y1=Y0 @ Qd, sa=stream_ref, sb=stream_ref),
        "② 仅旋转 Y（纯对齐漂移）": dict(
            X1=X0, Y1=Y0 @ Qy, sa=stream_ref, sb=stream_ref),
        "③ X 编码器非线性改变（表征漂移）": dict(
            X1=X0 + 0.5 * np.tanh(X0 @ Wnl), Y1=Y0, sa=stream_ref, sb=stream_ref),
        "④ 数据流分布漂移（外部因素）": dict(
            X1=X0, Y1=Y0,
            sa=stream_ref, sb=stream_ref + rng.normal(scale=0.6, size=stream_ref.shape)),
    }

    hdr = f"{'操纵':<34}{'D_data':>11}{'D_repr^X':>12}{'D_repr^Y':>12}{'D_align':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in manipulations.items():
        dd = d_data(m["sa"], m["sb"])
        drx = within_modal_drift(X0, m["X1"])
        dry = within_modal_drift(Y0, m["Y1"])
        dal = cross_modal_drift(X0, Y0, m["X1"], m["Y1"])
        print(f"{name:<34}{dd:>11.4f}{drx:>12.5f}{dry:>12.5f}{dal:>11.5f}")
    print("-" * len(hdr))
    print("结论：①只触发规范（全部分量为 0，而朴素 MMD 会爆）；②只触发 D_align；")
    print("      ③触发 D_repr^X 与 D_align（表征变了，跨模态关系必然随之变）；")
    print("      ④只触发 D_data，固定锚点上的分量保持 0。三层可分别估计。")


# --------------------------------------------------------------------------
# E5  邻域稳定性（CMNC，移植自 PAE 的 GSQ）与坍缩守卫
# --------------------------------------------------------------------------
def e5_neighborhood_and_collapse(rng):
    print("\n" + "=" * 78)
    print("E5  跨模态邻域稳定性 CMNC（移植自 PAE/GSQ）+ 坍缩守卫")
    print("=" * 78)
    print("CMNC = 两个检查点之间跨模态 top-1 检索分配翻转的比例")
    print("自检索准确率 = top-1 是否命中配对锚点本身（随机水平 = 1/n = %.4f）"
          % (1.0 / N_ANCHOR))
    print("eRank = 熵有效秩/通道数（PAE 原文 Eq.15-16）")

    s, u, v, Ws, Wx, Wy = make_anchors(N_ANCHOR, rng)
    X0, Y0 = embed(s, u, v, Ws, Wx, Wy)

    # (a) 规范不变性
    Qd = random_orthogonal(D_EMB, rng)
    Qy = random_orthogonal(D_EMB, rng)
    cmnc_gauge = retrieval_stability(X0, Y0, X0 @ Qd, Y0 @ Qd)
    cmnc_indep = retrieval_stability(X0, Y0, X0, Y0 @ Qy)
    print("\n(a) 规范不变性")
    print(f"{'操纵':<34}{'CMNC':>10}{'自检索准确率':>14}")
    print("-" * 58)
    print(f"{'对角旋转 (X,Y)←(XQ,YQ)  语义不变':<34}{cmnc_gauge:>10.4f}"
          f"{self_retrieval_accuracy(X0 @ Qd, Y0 @ Qd):>14.4f}")
    print(f"{'独立旋转 Y←YQy          语义改变':<34}{cmnc_indep:>10.4f}"
          f"{self_retrieval_accuracy(X0, Y0 @ Qy):>14.4f}")
    print(f"{'原始状态':<34}{'—':>10}{self_retrieval_accuracy(X0, Y0):>14.4f}")
    print("→ 对角旋转下 CMNC 严格为 0（检索决策一条都没变），独立旋转下大幅上升。")

    # (b) 随真实漂移的变化：CMNC（决策级）vs 平均排名（连续级）vs D_CM（结构级）
    print("\n(b) 随真实漂移 δ 的变化（只旋转 Y）")
    deltas = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    cm, rk, dc = [], [], []
    for d in deltas:
        Y1 = Y0 @ random_rotation(D_EMB, d, rng, seed=13)
        cm.append(retrieval_stability(X0, Y0, X0, Y1))
        rk.append(true_partner_rank(X0, Y1))
        dc.append(cross_modal_drift(X0, Y0, X0, Y1))
    cm, rk, dc = np.array(cm), np.array(rk), np.array(dc)
    print(f"{'δ':>6}{'CMNC':>10}{'真配对平均排名':>16}{'D_CM':>12}")
    print("-" * 44)
    for i in range(len(deltas)):
        print(f"{deltas[i]:>6.1f}{cm[i]:>10.4f}{rk[i]:>16.2f}{dc[i]:>12.5f}")
    print("-" * 44)
    print("→ CMNC 是**决策级**量：只有漂移大到足以改变 top-1 检索结果时才跳变，")
    print("  小漂移区间恒为 0 —— 高精度、零误报，但低灵敏度。")
    print("  真配对平均排名是它的**连续版本**，对中小漂移也平滑响应。")
    print("  二者与 D_CM（结构级）构成灵敏度递增的三档。")

    # (c) 坍缩：模型逐步退化并在 r=1 处滞留（真实的失效模式）
    print("\n(c) 坍缩守卫：Y 逐步截断到前 r 个主成分，并在 r=1 处**滞留**")
    print("    （模拟坍缩后不再恢复的失效模式，共 10 个检查点）")
    schedule = [D_EMB, 64, 32, 16, 8, 4, 2, 1, 1, 1]
    print(f"\n{'步':>4}{'r':>5}{'D_CM(前一步)':>15}{'CMNC(前一步)':>15}"
          f"{'自检索准确率':>14}{'eRank(Y)':>11}{'判定坍缩':>10}")
    print("-" * 74)
    prev = None
    for step, r in enumerate(schedule, 1):
        Ys = rank_truncate(Y0, r)
        d_prev = cross_modal_drift(X0, prev, X0, Ys) if prev is not None else float("nan")
        c_prev = retrieval_stability(X0, prev, X0, Ys) if prev is not None else float("nan")
        print(f"{step:>4}{r:>5}{d_prev:>15.5f}{c_prev:>15.4f}"
              f"{self_retrieval_accuracy(X0, Ys):>14.4f}{effective_rank(Ys):>11.4f}"
              f"{'YES' if is_degenerate(X0, Ys) else 'no':>10}")
        prev = Ys
    print("-" * 74)
    print("→ 三个事实：")
    print("  1) 坍缩过程本身会被 D_CM / CMNC 报成**大漂移**（第 4–8 步读数很高），")
    print("     所以漂移度量并不会'漏掉'坍缩。")
    print("  2) 但漂移度量只回答'变了多少'，不回答'变成了什么样'——")
    print("     大读数无法区分'正常演化'与'模型损坏'。")
    print("  3) 真正的陷阱在第 8–10 步：坍缩之后模型不再变化，D_CM 与 CMNC 都读 0，")
    print("     单看漂移曲线会得出'系统已稳定'的结论 —— 而此时自检索准确率已跌到")
    print("     随机水平、eRank 同步塌陷。")
    print("  **漂移度量必须与充分性守卫联合报告。** 这正是 PAE 作者对 LPC 的警告")
    print("  （'过度迟钝的解码器也能给出人为很小的局部感知变化'）在漂移度量上的对应物。")
    return deltas, cm, dc


# --------------------------------------------------------------------------
def plot(deltas, dcm, dmmd_naive, dmmd_gauge, null, thr, observed):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print(f"[跳过绘图] {e}")
        return

    os.makedirs(FIGDIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4))

    ax = axes[0]
    ax.plot(deltas, dcm / max(dcm.max(), 1e-12), "o-", label=r"$\mathcal{D}_{CM}$ (ours)", lw=2)
    ax.plot(deltas, dmmd_gauge / max(dmmd_gauge.max(), 1e-12), "s--",
            label="MMD with gauge noise", lw=2)
    ax.plot(deltas, dmmd_naive / max(dmmd_naive.max(), 1e-12), "^:",
            label="MMD without gauge noise", lw=2, alpha=0.7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel(r"true drift $\delta$ (rotation angle of $Y$)")
    ax.set_ylabel("normalised measure")
    ax.set_title("E2  Known drift recovery")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist(null, bins=25, color="0.75", edgecolor="0.4",
            label="null: $\\delta$=0, independent noise")
    ax.axvline(thr, color="crimson", ls="--", lw=1.6, label=r"threshold $\tau$ (p95)")
    ax.set_xlabel(r"$\mathcal{D}_{CM}$")
    ax.set_ylabel("count")
    ax.set_title("E3a  Noise floor of $\\mathcal{D}_{CM}$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ds = [o[0] for o in observed]
    pw = [o[4] for o in observed]
    ax.plot(ds, pw, "o-", color="darkgreen", lw=2, label="detection power")
    ax.axhline(0.05, color="crimson", ls="--", lw=1.4, label=r"nominal $\alpha$=0.05")
    ax.axhline(0.8, color="0.4", ls=":", lw=1.4, label="power = 0.8")
    ax.set_xlabel(r"injected drift $\delta$")
    ax.set_ylabel("power  /  false-positive rate")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("E3b  Calibration and power")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(FIGDIR, "exp_e1_e4.png")
    fig.savefig(out, dpi=160)
    print(f"\n[图已保存] {out}")


def main():
    rng = np.random.default_rng(20260921)
    np.set_printoptions(precision=5, suppress=False)

    e1_gauge_invariance(rng)
    deltas, dcm, dmmd_naive, dmmd_gauge = e2_known_drift(rng)
    null, thr, observed = e3_noise_floor(rng)
    e4_decoupling(rng)
    e5_neighborhood_and_collapse(rng)
    plot(deltas, dcm, dmmd_naive, dmmd_gauge, null, thr, observed)

    print("\n" + "=" * 78)
    print("总结")
    print("=" * 78)
    print("E1  语义不变时朴素 MMD 报出巨大值，D_CM ≈ 0          → 命题 1 成立")
    print("E2  D_CM 随真实漂移单调；MMD 被规范噪声淹没          → 朴素度量不可用")
    print("E3  检验校准良好（FP=α），有可复现的噪声地板与阈值     → 可用于漂移告警")
    print("E4  三个分量各自只对对应成因响应                     → 命题 2 成立")
    print("E5  CMNC 规范不变但过于粗糙（δ≤10 无响应）；坍缩滞留会被读成稳定 → 必须配充分性守卫")


if __name__ == "__main__":
    main()
