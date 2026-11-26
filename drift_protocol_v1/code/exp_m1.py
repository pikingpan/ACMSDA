"""
exp_m1.py
=========
**EXP-M1：局部 $\lambda$ 是否优于最优全局 $\lambda$**（创新点 4 的核心断言）

机制
----
$$\mathcal L=\mathcal L_{\text{InfoNCE}}
+\sum_i\sum_l \lambda_{l,c(i)}\big\|\hat v_{l,i}-\hat t_{l,i}\big\|_2^2$$

* $\hat v_{l,i},\hat t_{l,i}$：第 $l$ 层经**读出头**投到共享空间后的视觉/文本特征，
  L2 归一化。二者之差就是该层"两塔不对齐"的程度。
* $\lambda_{l,c}$ 是 (层 $l$, 概念 $c$) 处的**局部对齐强度**：
  漂移重、耦合坏的地方多压一点，其余地方少压甚至不压。

**为什么不用"拉回预训练参考"**：CUB 上零样本 CLIP 的检索很弱
（$t_0$ 验证集类准确率 0.122），细调把它提到 0.305 以上——
**参考状态比重调后更差**，向参考拉只会变坏，$\lambda$ 最优值恒为 0，
局部与全局无从比较。局部对齐强度没有这个问题：它压的是"两塔彼此不一致"，
与参考无关。

三种 $\lambda$ 方案
------------------
| 方案 | 形式 | 自由参数 |
|---|---|---|
| **G** 全局 | $\lambda_{l,c}=\lambda$ | 1 |
| **L** 逐层 | $\lambda_{l,c}=s\,\tilde d_l$ | 12 个**导出**值 + 尺度 $s$ |
| **LC** 逐层×概念 | $\lambda_{l,c}=s(1+\tilde\mu_l+\tilde\nu_c)$ | 12+200 个**导出**值 + 尺度 $s$ |

$\tilde d_l,\tilde\mu_l,\tilde\nu_c$ 由**实测漂移**导出（不是自由参数），
只有尺度 $s$ 在验证集网格上调。**全局基线在同一个网格上做完整搜索**——
这是自设的下限，不允许用"随手取的 $\lambda$"衬托自己的方法。

两个漂移条件（平均噪声率匹配）
----------------------------
* **HET**：随机 100 类注入 80% 错误对应，另 100 类干净 → 概念间异质
  （`--noise-rate` 可改这个强度做剂量-反应；脏类集合不变）
* **HOM**：全部 200 类各 40% → 概念间同质（**H0 对照**）

HOM 上局部方案**不应**有增益。若在 HOM 上也"赢"，说明增益来自别处
（例如更多参数带来的隐式正则），核心断言不成立。

用法
----
    # 1) 先跑 pilot（λ=0）拿到实测漂移，并落盘锚点特征
    python exp_m1.py --condition HET --value 0 --epochs 6 --tag het_pilot
    # 2) 由 pilot 的锚点特征算逐层/逐概念漂移
    python concept_drift.py --tag het_pilot
    # 3) 三个方案在同一验证网格上比较
    python exp_m1.py --condition HET --scheme G  --value 0 --tag het_G0
    python exp_m1.py --condition HET --scheme LC --value 1 --drift-json ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
ANCHOR_DIR = os.path.join(ROOT, "data", "anchor_cub2000")
TRAIN_DIR = os.path.join(ROOT, "data", "train_cub3000")
REF_DIR = os.path.join(ROOT, "data", "expm1_ref")
RESULT_DIR = os.path.join(ROOT, "results")
FEAT_DIR = os.path.join(ROOT, "data", "expm1_feats")

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
N_VAL = 600
SPLIT_SEED = 20261002


def _names(anchor_dir: str, train_dir: str):
    """自动取目录下的 manifest 名，避免写死 cub-test-2000。"""
    import cub_data

    return cub_data.find_manifest(anchor_dir), cub_data.find_manifest(train_dir)


# --------------------------------------------------------------------------
# 池化（用同一个 extractor 的 hooks，避免重复注册）
# --------------------------------------------------------------------------


def pooled_layers(ex, model, preprocess, tokenizer, images, texts, device,
                  batch_size: int = 48, want_grad: bool = False):
    """返回 (V, T)：各层池化特征，形状 (N, L, D)，float32，**逐层 L2 归一化**。

    视觉取 CLS（序列第 0 位），文本取 EOT（token id 最大者）——
    与 `layerwise_drift.CLIPExtractor` 的 ``pool="token"`` 一致。
    """
    import torch

    nv, nt = ex.n_vis, ex.n_txt
    vis = {l: [] for l in range(nv)}
    txt = {l: [] for l in range(nt)}
    ctx = torch.enable_grad() if want_grad else torch.no_grad()
    with ctx:
        for s in range(0, len(images), batch_size):
            b = [images[i] for i in range(s, min(s + batch_size, len(images)))]
            ex._vis.clear()
            _ = model.encode_image(torch.stack([preprocess(im) for im in b])
                                   .to(device))
            for l in range(nv):
                vis[l].append(ex._readout(
                    ex._pool(ex._vis[l], len(b), ex.vis_seq), "vis"
                ).float().cpu())
        for s in range(0, len(texts), batch_size):
            b = texts[s:s + batch_size]
            ex._txt.clear()
            toks = tokenizer(b).to(device)
            _ = model.encode_text(toks)
            eot = toks.argmax(dim=-1)
            for l in range(nt):
                txt[l].append(ex._readout(
                    ex._pool(ex._txt[l], len(b), ex.txt_seq, sel=eot), "txt"
                ).float().cpu())
    V = torch.stack([torch.cat(vis[l], 0) for l in range(nv)], dim=1).numpy()
    T = torch.stack([torch.cat(txt[l], 0) for l in range(nt)], dim=1).numpy()

    def nrm(A):
        return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-8)
    return nrm(V).astype(np.float32), nrm(T).astype(np.float32)


def build_reference(ex, model, preprocess, tokenizer, device, images, texts,
                    tag: str, force: bool = False):
    os.makedirs(REF_DIR, exist_ok=True)
    p = os.path.join(REF_DIR, f"ref_{tag}.npz")
    if os.path.exists(p) and not force:
        z = np.load(p)
        print(f"[ref] 复用参考特征 {tag} vis{z['vis'].shape}")
        return z["vis"], z["txt"]
    print(f"[ref] 编码参考特征 {tag}（{len(images)} 张）…")
    t0 = time.time()
    V, T = pooled_layers(ex, model, preprocess, tokenizer, images, texts, device)
    np.savez_compressed(p, vis=V, txt=T)
    print(f"[ref] vis{V.shape} txt{T.shape}，用时 {time.time() - t0:.1f}s")
    return V, T


# --------------------------------------------------------------------------
# λ 方案
# --------------------------------------------------------------------------


def _unit_shape(d: np.ndarray, gate_mask=None) -> np.ndarray:
    """把逐层/逐概念漂移转成**可安全乘进 λ 的形状**，归一化到 max|·| = 1。

    输入来自 ``additive_fit``，**已去均值**（mean ≈ 0）。因此有两个坑：

    1. **不能除以均值**。旧实现写的是 ``mu / max(mu.mean(), 1e-12)``，
       而 ``mu.mean() == 0`` ⇒ 落到钳位值 ``1e-12`` ⇒ 形状被放大到 $10^{11}$。
       （实测：``d_layer`` 逐层为 −0.0857 … +0.0554，均值为 0。）
    2. **不能直接当 λ**。去均值后有正有负，负 λ 等于**奖励**两塔不对齐。

    所以这里只返回**形状**，由 ``λ = s·(1 + a·shape)`` 组装，且 a < 1 保证 λ > 0。

    门控外的层形状置 0 ⇒ 那些层 λ = s（**回到全局基线**），而不是 λ = 0：
    门控只说明"没有证据做逐层调整"，不足以支持"这些层不应受任何对齐"
    这个更强的断言。
    """
    d = np.asarray(d, float).copy()
    if gate_mask is not None:
        m = np.asarray(gate_mask, float)
        d = d * m
        n_active = float(m.sum())
        if n_active <= 0:
            return np.zeros_like(d)        # 全部被门控掉 ⇒ 退化为全局
        # **只在通过门控的层上去均值**。若先掩码再做全局去均值，
        # 负的均值会被散布到门控外的层上 ⇒ 那些层 λ ≠ value（实测偏移 8%）。
        d = d - (d.sum() / n_active) * m
    else:
        d = d - d.mean()
    scale = float(np.max(np.abs(d)))
    if scale < 1e-12:
        return np.zeros_like(d)            # 无形状可分配 ⇒ 退化为全局
    return d / scale


def make_lambda(scheme: str, L: int, C: int, value: float,
                d_layer=None, d_concept=None, one_layer: int | None = None,
                one_concept: int | None = None, amplitude: float = 0.0,
                gate_mask=None, rand_seed: int = 0) -> np.ndarray:
    """返回 (L, C) 的 λ 矩阵。

    统一形式 ``λ_l = value · (1 + amplitude · shape_l)``，``shape`` 归一化到
    max|·| = 1、mean = 0。因此：

    * ``amplitude = 0`` ⇒ λ 恒等于 ``value``，**与方案 G 逐元素相同**（G 嵌套在 L 内）；
    * ``0 < amplitude < 1`` ⇒ λ 在 ``value·(1±amplitude)`` 间变化，**恒为正**；
    * ``value`` 是 λ 的**均值**（对齐强度预算），``amplitude`` 是**层间差异化程度**。
      两个参数都在验证集上搜。

    方案
    ----
    * ``G``     : 常数 ``value``（全局基线，amplitude 被忽略）
    * ``L``     : 逐层漂移形状（**主方案**）
    * ``Lrev``  : 形状取反 ⇒ **方向对照**。若 L 赢而 Lrev 也赢，
                  说明增益来自"λ 非均匀"而非"漂移指向的层"。
    * ``Lrand`` : 形状在层间**随机置换** ⇒ λ 的**多重集完全相同**，
                  只有层指派被打乱。**最紧的对照**：检验层序是否真有信息。
    * ``LC``    : 逐层 + 逐概念形状（**已降级为对照**，概念维信号有天花板）
    * ``ONE``   : 只有第 ``one_layer`` 层为 ``value``（单层消融）
    * ``ONEC``  : 只有第 ``one_concept`` 个概念为 ``value``（单概念消融）

    ``ONE`` / ``ONEC`` / ``G`` 的行为与旧实现一致（旧结果可复现）。
    ``L`` / ``LC`` 的行为已修正——旧实现会把形状放大 $10^{11}$ 倍并产生负 λ，
    **从未成功运行过**（`results/m1_*.json` 中没有任何 scheme=L/LC 的记录）。
    """
    if scheme == "G":
        return np.full((L, C), float(value), dtype=np.float32)
    if scheme == "ONE":
        if one_layer is None:
            raise ValueError("scheme=ONE 需要 one_layer")
        m = np.zeros((L, C), dtype=np.float32)
        m[int(one_layer), :] = float(value)
        return m
    if scheme == "ONEC":
        if one_concept is None:
            raise ValueError("scheme=ONEC 需要 one_concept")
        m = np.zeros((L, C), dtype=np.float32)
        m[:, int(one_concept)] = float(value)
        return m
    if d_layer is None:
        raise ValueError(f"scheme={scheme} 需要逐层漂移 d_layer")

    if scheme == "L":
        shape = _unit_shape(d_layer, gate_mask)
        lam = float(value) * (1.0 + float(amplitude) * shape[:, None])
        lam = np.repeat(lam, C, axis=1)
    elif scheme == "Lrev":
        shape = _unit_shape(d_layer, gate_mask)
        lam = float(value) * (1.0 - float(amplitude) * shape[:, None])
        lam = np.repeat(lam, C, axis=1)
    elif scheme == "Lrand":
        shape = _unit_shape(d_layer, gate_mask)
        shape = np.random.default_rng(int(rand_seed)).permutation(shape)
        lam = float(value) * (1.0 + float(amplitude) * shape[:, None])
        lam = np.repeat(lam, C, axis=1)
    elif scheme == "LC":
        if d_concept is None:
            raise ValueError("scheme=LC 需要逐概念漂移 d_concept")
        mu = _unit_shape(d_layer, gate_mask)
        nu = _unit_shape(d_concept, gate_mask)
        S = mu[:, None] + nu[None, :]
        mx = float(np.max(np.abs(S)))
        S = S / mx if mx > 1e-12 else S
        lam = float(value) * (1.0 + float(amplitude) * S)
    else:
        raise ValueError(f"未知 scheme {scheme}")

    lam = lam.astype(np.float32)
    if not np.all(np.isfinite(lam)):
        raise ValueError(f"scheme={scheme} 产生非有限 λ")
    if lam.min() < 0:
        raise ValueError(
            f"scheme={scheme} 产生负 λ={lam.min():.4g}"
            f"（amplitude={amplitude} 过大）；负 λ 会奖励不对齐")
    return lam


# --------------------------------------------------------------------------
# 概念条件化的噪声注入
# --------------------------------------------------------------------------


def noise_rates(condition: str, labels: np.ndarray, n_classes: int,
                seed: int = 7, dirty_rate: float = 0.8) -> np.ndarray:
    """每个样本的错误对应概率。

    HET：随机半数类以 ``dirty_rate`` 概率配错文本，另半数类完全干净。
    dirty_rate=0.8 时平均噪声率 0.4（与 HOM 的平均水平一致，便于对照）。

    **污染类集合只由 seed 决定，与 dirty_rate 无关** ⇒ 三档噪声率共享同
    一组脏类，AUC 可直接跨档比较，构成剂量-反应曲线。
    """
    if condition == "NONE":
        return np.zeros(len(labels))
    if condition == "HOM":
        return np.full(len(labels), 0.4)
    if condition == "HET":
        rng = np.random.default_rng(seed)
        dirty = set(rng.choice(n_classes, size=n_classes // 2,
                               replace=False).tolist())
        return np.array([dirty_rate if int(l) in dirty else 0.0
                         for l in labels])
    raise ValueError(condition)


def dirty_classes(condition: str, n_classes: int, seed: int = 7) -> list[int]:
    if condition != "HET":
        return list(range(n_classes))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_classes, size=n_classes // 2,
                             replace=False).tolist())


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def run(condition: str, scheme: str, value: float, epochs: int = 8,
        batch_size: int = 48, lr: float = 1e-4, seed: int = SPLIT_SEED,
        drift_json: str | None = None, tag: str = "", save_anchor: bool = True,
        one_layer: int | None = None, one_concept: int | None = None,
        use_gate: bool = True, anchor_dir: str | None = None,
        train_dir: str | None = None, verbose: bool = True,
        noise_rate: float | None = None, amplitude: float = 0.0,
        rand_seed: int = 0):
    anchor_dir = anchor_dir or ANCHOR_DIR
    train_dir = train_dir or TRAIN_DIR
    import torch
    import open_clip
    import cub_data
    from layerwise_drift import CLIPExtractor, ensure_hf_endpoint
    from train_trajectory import apply_lora, lora_parameters

    ensure_hf_endpoint(verbose=False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(FEAT_DIR, exist_ok=True)
    tag = tag or f"{condition}_{scheme}{value:g}"

    anchors_imgs, anchors_txts, anchors_lab, _, man_a = cub_data.load(
        anchor_dir, _names(anchor_dir, train_dir)[0])
    imgs, txts, labs, _, man_t = cub_data.load(
        train_dir, _names(anchor_dir, train_dir)[1])
    C = int(man_a["n_classes"])
    print("=" * 96)
    print(f"EXP-M1　条件={condition}　方案={scheme}　value={value}　tag={tag}")
    print("=" * 96)
    print(f"训练集 {len(imgs)} 张 / 锚点集 {len(anchors_imgs)} 张 / {C} 类")

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(imgs))
    va_idx, tr_idx = np.sort(perm[:N_VAL]), np.sort(perm[N_VAL:])
    print(f"训练 {len(tr_idx)} / 验证 {len(va_idx)}（λ 网格只在验证集上调）")

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    # 唯一的 extractor：全程复用同一组 hooks。
    # **detach=False 是必须的**——层特征要参与损失，detach 后梯度不回流，
    # λ 就只是个装饰（实测：λ=0 与 λ=3 的检索指标逐位相同）。
    ex = CLIPExtractor(model_name=MODEL_NAME, readout="raw", pool="token",
                       model=model, preprocess=preprocess,
                       tokenizer=tokenizer, device=device, detach=False,
                       verbose=False)
    L = ex.n_vis

    Vref = Tref = None
    Vref_t = Tref_t = None

    apply_lora(model, r=8, alpha=16, verbose=False)
    params = lora_parameters(model) + [model.logit_scale]

    d_layer = d_concept = None
    gate_mask = None
    if scheme in ("L", "Lrev", "Lrand", "LC"):
        if not drift_json or not os.path.exists(drift_json):
            raise SystemExit(f"scheme={scheme} 需要 --drift-json")
        with open(drift_json, encoding="utf-8") as f:
            dj = json.load(f)
        # 一律用**未门控的完整形状** + 显式 mask。
        # 不用 d_layer_gated：它把门控外的层置 0，会让那些层 λ=0——
        # 这是个强断言。我们要的是"无证据调整"⇒ λ 回到全局基线 value。
        d_layer = dj["d_layer"]
        if use_gate and "gate" in dj:
            gate_mask = np.array(dj["gate"]["mask"], bool)
            print(f"[λ] 门控 {int(gate_mask.sum())}/{len(gate_mask)} 层通过"
                  f"（未通过的层 λ 回到全局基线 value）")
        else:
            print("[λ] 未门控：全部层参与形状分配")
        if scheme == "LC":
            d_concept = dj["d_concept_class"]
    lam = make_lambda(scheme, L, C, value, d_layer, d_concept,
                      one_layer=one_layer, one_concept=one_concept,
                      amplitude=amplitude, gate_mask=gate_mask,
                      rand_seed=rand_seed)
    print(f"λ 矩阵 {lam.shape}：min={lam.min():.4f} max={lam.max():.4f} "
          f"mean={lam.mean():.4f}（非零元素占比 "
          f"{(lam > 0).mean():.2%}）")
    if scheme in ("L", "Lrev", "Lrand", "LC"):
        # 逐层 λ 是论文要报的量：它显示"强度被分配到哪里"
        per_layer = lam.mean(axis=1)
        print(f"[λ] 逐层均值：" + " ".join(f"{v:.4f}" for v in per_layer))
        spread = per_layer.max() / max(per_layer.min(), 1e-12)
        print(f"[λ] 层间跨度 max/min = {spread:.3f}×"
              f"（amplitude={amplitude:g}）")
    lam_t = torch.tensor(lam, device=device)

    _dirty_rate = 0.8 if noise_rate is None else float(noise_rate)
    rates = noise_rates(condition, np.array(labs), C, dirty_rate=_dirty_rate)
    dirty = dirty_classes(condition, C)
    print(f"噪声率：脏类每样本 {_dirty_rate:g}，全局均值 {rates.mean():.3f}；"
          f"HET 污染类 {len(dirty)} 个（{'HET' if condition == 'HET' else '全部'}）")

    opt = torch.optim.AdamW(params, lr=lr)
    steps_per_epoch = max(1, len(tr_idx) // batch_size)
    total = epochs * steps_per_epoch
    cap_rng = np.random.default_rng(seed + 1)
    log = []
    t_start = time.time()

    def retrieval(idx):
        """在给定索引的候选池内做图→文检索。

        用 head 读出（模型真实输出）⇒ **取最后一层**，不是层均值。
        """
        model.eval()
        ex.readout_mode = "head"
        with torch.no_grad():
            V, T = pooled_layers(ex, model, preprocess, tokenizer,
                                 [imgs[int(i)] for i in idx],
                                 [txts[int(i)] for i in idx], device)
        ex.readout_mode = "raw"
        V, T = V[:, -1, :], T[:, -1, :]
        S = V @ T.T
        n = len(idx)
        top = S.argmax(1)
        r1 = float(np.mean(top == np.arange(n)))
        cls = float(np.mean([labs[int(idx[top[k]])] == labs[int(idx[k])]
                             for k in range(n)]))
        model.train()
        return {"n": n, "r1_i2t": r1, "cls_acc": cls}

    def align_eval(idx):
        """验证集上按 λ 加权的「两塔逐层不一致」，即训练里那一项。"""
        if float(lam_t.max()) <= 0:
            return 0.0
        model.eval()
        ex.readout_mode = "head"
        with torch.no_grad():
            V, T = pooled_layers(ex, model, preprocess, tokenizer,
                                 [imgs[int(i)] for i in idx],
                                 [txts[int(i)] for i in idx], device)
        ex.readout_mode = "raw"
        Vt = torch.tensor(V, device=device)
        Tt = torch.tensor(T, device=device)
        per = ((Vt - Tt) ** 2).sum(-1)                        # (n, L)
        w = lam_t[:, torch.tensor(labs[idx], device=device)].t()
        model.train()
        return float((w * per).mean())

    print(f"\n[t0] 验证集检索：{retrieval(va_idx)}")
    for ep in range(epochs):
        order = np.random.permutation(len(tr_idx))
        for b in range(steps_per_epoch):
            sel = order[b * batch_size:(b + 1) * batch_size]
            if len(sel) < 8:
                continue
            gidx = tr_idx[sel]
            imgs_b = [imgs[int(i)] for i in gidx]
            txts_b = [txts[int(i)] for i in gidx]
            r = rates[gidx]
            hit = cap_rng.random(len(gidx)) < r
            src = cap_rng.permutation(len(gidx))
            txts_b = [txts_b[int(src[k])] if hit[k] else txts_b[k]
                      for k in range(len(gidx))]

            model.train()
            opt.zero_grad(set_to_none=True)
            need_align = float(lam_t.max()) > 0
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                xi = torch.stack([preprocess(im) for im in imgs_b]).to(device)
                toks = tokenizer(txts_b).to(device)
                eot = toks.argmax(dim=-1)
                ex._vis.clear()
                ex._txt.clear()
                # 层特征必须用 head 读出（投到共享空间后才能两塔相减）
                ex.readout_mode = "head"
                fi = model.encode_image(xi).float()
                ft = model.encode_text(toks).float()
                if need_align:
                    Vl = torch.stack(
                        [ex._readout(ex._pool(ex._vis[l], len(gidx), ex.vis_seq),
                                     "vis").float() for l in range(ex.n_vis)], dim=1)
                    Tl = torch.stack(
                        [ex._readout(ex._pool(ex._txt[l], len(gidx), ex.txt_seq,
                                              sel=eot), "txt").float()
                         for l in range(ex.n_txt)], dim=1)
                ex.readout_mode = "raw"
                fi = fi / fi.norm(dim=-1, keepdim=True)
                ft = ft / ft.norm(dim=-1, keepdim=True)
                lg = model.logit_scale.exp().clamp(max=100.0) * fi @ ft.t()
                lab = torch.arange(len(gidx), device=device)
                loss = 0.5 * (torch.nn.functional.cross_entropy(lg, lab)
                              + torch.nn.functional.cross_entropy(lg.t(), lab))
                if need_align:
                    # 局部对齐强度：λ_{l,c} 加权「两塔在第 l 层的不一致」
                    Vl = Vl / Vl.norm(dim=-1, keepdim=True)
                    Tl = Tl / Tl.norm(dim=-1, keepdim=True)
                    per = ((Vl - Tl) ** 2).sum(-1)                       # (B, L)
                    cc = torch.tensor(labs[gidx], device=device)
                    w = lam_t[:, cc].t()                                 # (B, L)
                    loss = loss + (w * per).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        if verbose:
            print(f"  ep {ep + 1}/{epochs}  loss={float(loss.detach()):.4f}")

    val = retrieval(va_idx)
    ds = align_eval(va_idx)
    print(f"\n最终 验证集：{val}　加权对齐损失={ds:.4f}")

    # ---- 锚点集检索（最终指标）----
    from layerwise_drift import AnchorSet
    anchor_set = AnchorSet(
        anchors_imgs, anchors_txts,
        meta={"source": man_a["dataset"], "split": "test",
              "seed": SPLIT_SEED, "n": len(anchors_imgs),
              "content_hash": man_a["content_hash"]})
    model.eval()
    ex.readout_mode = "head"
    with torch.no_grad():
        snap = ex.snapshot(anchor_set, batch_size=64)
    from layer_alignment import retrieval_metrics
    bench = retrieval_metrics(*snap[L - 1])
    # 类级检索准确率：检索到的文本是否同种
    S = snap[L - 1][0] @ snap[L - 1][1].T
    top = S.argmax(1)
    cls_hit = float(np.mean([anchors_lab[top[k]] == anchors_lab[k]
                             for k in range(len(anchors_lab))]))
    bench["class_acc"] = cls_hit
    print(f"锚点集（{len(anchors_imgs)} 候选，head 读出）："
          f"i2t R@1={bench['i2t_R@1']:.4f} R@5={bench['i2t_R@5']:.4f} "
          f"t2i R@1={bench['t2i_R@1']:.4f} 类准确率={cls_hit:.4f}")

    # ---- 落盘锚点逐层特征（供 concept_drift.py 用）----
    ex.readout_mode = "raw"
    if save_anchor:
        print("[feat] 编码锚点逐层特征（raw）…")
        with torch.no_grad():
            Va, Ta = pooled_layers(ex, model, preprocess, tokenizer,
                                   anchors_imgs, anchors_txts, device)
        p = os.path.join(FEAT_DIR, f"{tag}_anchor.npz")
        np.savez_compressed(p, vis=Va, txt=Ta,
                            labels=np.array(anchors_lab))
        np.savez_compressed(os.path.join(FEAT_DIR, f"{tag}_meta.npz"),
                            va_idx=va_idx, tr_idx=tr_idx)
        print(f"[feat] 写入 {p} vis{Va.shape}")

    ex.close()
    out = {
        "tag": tag, "condition": condition, "scheme": scheme, "value": value,
        "amplitude": float(amplitude), "rand_seed": int(rand_seed),
        "one_layer": one_layer, "one_concept": one_concept,
        "use_gate": bool(use_gate),
        "gate_mask": (None if gate_mask is None
                      else np.asarray(gate_mask).astype(int).tolist()),
        "lambda_per_layer": lam.mean(axis=1).tolist(),
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
        "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)),
        "n_anchor": len(anchors_imgs), "n_classes": C,
        "noise_mean": float(rates.mean()),
        "noise_rate_per_dirty_class": float(_dirty_rate),
        "n_dirty_classes": len(dirty) if condition == "HET" else C,
        "lambda_stats": {"min": float(lam.min()), "max": float(lam.max()),
                         "mean": float(lam.mean()),
                         "nonzero_frac": float((lam > 0).mean())},
        "val": val, "val_weighted_align": ds,
        "anchor_bench": bench,
        "seconds": round(time.time() - t_start, 1),
    }
    p = os.path.join(RESULT_DIR, f"m1_{tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"写入 {p}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="HET", choices=["HET", "HOM", "NONE"])
    ap.add_argument("--scheme", default="G",
                    choices=["G", "L", "Lrev", "Lrand", "LC", "ONE", "ONEC"])
    ap.add_argument("--value", type=float, default=0.0,
                    help="λ 的均值（对齐强度预算）")
    ap.add_argument("--amplitude", type=float, default=0.0,
                    help="层间差异化程度 a ∈ [0,1)：λ_l = value·(1 + a·shape_l)。"
                         "a=0 时与 scheme=G 逐元素相同")
    ap.add_argument("--rand-seed", type=int, default=0,
                    help="scheme=Lrand 的形状置换种子")
    ap.add_argument("--one-layer", type=int, default=None)
    ap.add_argument("--one-concept", type=int, default=None)
    ap.add_argument("--no-gate", action="store_true",
                    help="λ 用未门控的逐层漂移（对照：门控是否有用）")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--noise-rate", type=float, default=None,
                    help="HET 脏类每个样本的配错概率（默认 0.8）；"
                         "只改强度，不改脏类集合")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--drift-json", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--anchor-dir", default=None)
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--anchor-feat-dir", default=None,
                    help="锚点特征落盘目录（默认 data/expm1_feats）")
    ap.add_argument("--no-anchor-feat", action="store_true")
    a = ap.parse_args()
    run(a.condition, a.scheme, a.value, epochs=a.epochs, batch_size=a.batch_size,
        lr=a.lr, seed=a.seed, drift_json=a.drift_json, tag=a.tag,
        save_anchor=not a.no_anchor_feat, one_layer=a.one_layer,
        one_concept=a.one_concept, use_gate=not a.no_gate,
        anchor_dir=a.anchor_dir, train_dir=a.train_dir,
        noise_rate=a.noise_rate, amplitude=a.amplitude,
        rand_seed=a.rand_seed)
