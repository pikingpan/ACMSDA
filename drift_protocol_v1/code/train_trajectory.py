"""
train_trajectory.py
===================
把漂移度量接到**真实微调轨迹**上——这是 W1–2 的收官实验，
也是"评测协议 v1"的可执行形式。

要证明什么
----------
1. **漂移是连续可测的**：在轨迹上逐检查点给出 $\mathcal D^{XX},\mathcal D^{YY},\mathcal D^{XY}$，
   而不是只给"训练前 / 训练后"两个点；
2. **标准指标在早期看不见漂移**（创新点 2 的阈值定律在真实轨迹上的体现）：
   噪声关联注入下，R@K 还稳着的时候剖面漂移已经上行；
3. **守卫必须成对报告**：每行都带自检索准确率与 eRank。

协议要点
--------
* **锚点集全程冻结**（COCO test 1000 张，content_hash 固定），训练集是
  ``restval``，二者零重叠（``train_data.py`` 有硬断言）；
* CCA 基只在 **t0**（尚未训练，等价于原始预训练模型）上、用**拟合子集**估计，
  之后冻结——"要测变化，必须先固定参考系"；
* LoRA 的 $B$ 初始化为 0，因此 **t0 就是原始预训练模型，漂移严格为 0**，
  这给了一条干净的零基线；
* 每个检查点都编码全部锚点（head 读出算 R@K，raw 读出算漂移）。

用法
----
    python train_trajectory.py --epochs 20
    python train_trajectory.py --epochs 20 --noise 0.6   # 噪声关联注入
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driftmetrics import (cosine_profile, effective_rank, profile_drift,  # noqa: E402
                          self_retrieval_accuracy)

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
ANCHOR_DIR = os.path.join(ROOT, "data", "anchor_coco1000")
TRAIN_DIR = os.path.join(ROOT, "data", "train_coco2000")
RESULT_DIR = os.path.join(ROOT, "results")
FEAT_DIR = os.path.join(ROOT, "data", "trajectory_feats")

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
SPLIT_SEED = 20260923
CCA_K = 64
CCA_RIDGE = 10.0


# --------------------------------------------------------------------------
# noisy-correspondence 基线的**单模型还原**（T2 实验；预注册见 notes/27）
# --------------------------------------------------------------------------
# 两个基线原版都带辅助网络（NCR 是 co-teaching 的对偶网络，BiCro 是置信度
# 估计器）。这里只做单模型还原，论文中必须写明 "single-model adaptation
# without the auxiliary selector / confidence network"。测量管线一字未改，
# 因此同种子的配对差（baseline - vanilla）是有意义的。
NC_METHODS = ("", "ncr", "bicro")


def nc_loss(lg, method: str = "", noise: float = 0.0):
    """返回 (loss, info)。``lg`` 是已乘 logit_scale 的 BxB logits。

    ``""``      原版对称 InfoNCE —— 必须与历史跑法逐位一致。
    ``"ncr"``   NCR (Huang et al., NeurIPS 2021) 的 divide-and-rectify：
                逐样本损失 ``l_sym`` 的 small-loss 准则选出 (1-noise) 比例作为
                干净集（贴近原版 co-teaching 的语义，用 small-loss 而非 peer
                network），干净集走普通行损失，噪声集走**硬纠正**——正样本
                换成非对角线上相似度最大的那个。
    ``"bicro"`` BiCro (Yang et al., CVPR 2023) 的双向一致性软标签：
                两个方向各自的软对应分布 p=softmax(lg,dim=1)、
                q=softmax(lg,dim=0) 逐元素相乘再按行归一化得到一致性软目标
                w（只有两个方向都指向同一对时才保留质量），detach 后作为
                软标签交叉熵的目标。
    """
    import torch
    import torch.nn.functional as F

    B = lg.shape[0]
    lab = torch.arange(B, device=lg.device)

    if method == "":
        return (0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.t(), lab)),
                {})

    if method == "ncr":
        l_i = F.cross_entropy(lg, lab, reduction="none")
        l_t = F.cross_entropy(lg.t(), lab, reduction="none")
        l_sym = (0.5 * (l_i + l_t)).detach()
        k = max(1, int(round((1.0 - noise) * B)))
        cut = torch.topk(l_sym, k, largest=False).values.max()
        s = (l_sym <= cut).float()                      # 1 = 干净集
        off = lg.detach().clone()
        off.fill_diagonal_(-float("inf"))
        jstar = off.argmax(dim=1)                       # 非对角最大相似度
        off_t = off.t().contiguous()
        istar = off_t.argmax(dim=1)
        hard_i = F.cross_entropy(lg, jstar, reduction="none")
        hard_t = F.cross_entropy(lg.t(), istar, reduction="none")
        loss = 0.5 * (s * l_i + (1 - s) * hard_i).mean() \
             + 0.5 * (s * l_t + (1 - s) * hard_t).mean()
        return loss, {"clean_frac": float(s.mean())}

    if method == "bicro":
        p = F.softmax(lg, dim=1)                        # p[i,j]: 图 i → 文 j
        q = F.softmax(lg, dim=0)                        # q[i,j]: 文 j → 图 i
        w = p * q                                       # 双向一致性
        w_i = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        wt = w.t()
        w_t = wt / wt.sum(dim=1, keepdim=True).clamp_min(1e-12)
        loss_i = -(w_i.detach() * F.log_softmax(lg, dim=1)).sum(dim=1).mean()
        loss_t = -(w_t.detach() * F.log_softmax(lg.t(), dim=1)).sum(dim=1).mean()
        return 0.5 * (loss_i + loss_t), {}

    raise ValueError("unknown nc method: %r" % (method,))


# --------------------------------------------------------------------------
# 极简 LoRA：不引入 peft，直接替换 open_clip 里的 nn.Linear
# --------------------------------------------------------------------------


class LoRALinear:
    """把 ``base`` 换成 ``base(x) + (alpha/r) * B(A(x))``，``base`` 冻结。

    $B$ 初始化为 0 是关键：**训练前模型与预训练模型逐位相同**，
    于是 t0 的漂移严格为 0，参考系无污染。
    """

    @staticmethod
    def wrap(base, r: int = 8, alpha: int = 16):
        import torch
        import torch.nn as nn

        class _LoRA(nn.Module):
            def __init__(self, base, r, alpha):
                super().__init__()
                self.base = base
                for p in self.base.parameters():
                    p.requires_grad_(False)
                self.r, self.scale = r, alpha / r
                # 必须按 base 的 device/dtype 建参：模型已迁到 GPU，
                # 新建的 Parameter 默认在 CPU，前向时会报设备不匹配。
                dev, dt = base.weight.device, base.weight.dtype
                self.A = nn.Parameter(torch.zeros(r, base.in_features,
                                                  device=dev, dtype=dt))
                self.B = nn.Parameter(torch.zeros(base.out_features, r,
                                                  device=dev, dtype=dt))
                nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
                nn.init.zeros_(self.B)

            def forward(self, x):
                return self.base(x) + self.scale * ((x @ self.A.t()) @ self.B.t())

            # open_clip 会**绕过 forward** 直接内省底层 Linear 的属性：
            # ResidualAttentionBlock.get_weight_dtype() 读 self.mlp.c_fc.weight.dtype。
            # 因此包装必须把这些属性代理出去，否则前向文本塔时会 AttributeError。
            @property
            def weight(self):
                return self.base.weight

            @property
            def bias(self):
                return self.base.bias

            @property
            def in_features(self):
                return self.base.in_features

            @property
            def out_features(self):
                return self.base.out_features

        return _LoRA(base, r, alpha)


def apply_lora(model, r: int = 8, alpha: int = 16, verbose: bool = True) -> list:
    """给两个塔 MLP 的 ``c_fc`` / ``c_proj`` 加 LoRA。

    为什么**不**包注意力的 ``out_proj``
    ----------------------------------
    open_clip 的 ``MultiheadAttention.forward`` 把 ``out_proj.weight`` 与
    ``out_proj.bias`` **直接**传给 ``F.multi_head_attention_forward``，
    并不调用 ``out_proj(x)``。因此用带 ``forward`` 的包装模块替换它，
    会在 fused op 里访问 ``.weight`` 时抛 ``AttributeError``。
    融合的 ``in_proj_weight`` 是单个 ``nn.Parameter``，同理无法用模块包装。

    包 MLP 是等效且干净的选择：MLP 占每个 block 约 2/3 的参数，
    且它与注意力共享残差流，改动会沿深度传播到**每一层**的隐表示——
    这正是逐层漂移分析需要的。
    """
    import torch.nn as nn

    targets = ("c_fc", "c_proj")
    wrapped = []

    def walk(module, prefix=""):
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear.wrap(child, r, alpha))
                wrapped.append(full)
            else:
                walk(child, full)

    walk(model.visual, "visual")
    walk(model.transformer, "transformer")
    if verbose:
        print(f"[lora] 替换 {len(wrapped)} 个 MLP 线性层（r={r}, alpha={alpha}）")
        print(f"       例：{wrapped[:2]} … {wrapped[-2:]}")
    return wrapped


def lora_parameters(model) -> list:
    return [p for n, p in model.named_parameters() if n.endswith((".A", ".B"))]


# --------------------------------------------------------------------------
# 训练对
# --------------------------------------------------------------------------


def build_pairs(train_dir: str, verbose: bool = True):
    from train_data import load

    images, caps, man = load(train_dir)
    if verbose:
        print(f"[data] 训练集 {len(images)} 张 × "
              f"{len(caps[0])} 条 caption = {len(images) * len(caps[0])} 对"
              f"（{man['dataset']}:{man['split']}）")
    return images, caps, man


# --------------------------------------------------------------------------
# 评测：漂移 + 守卫 + 标准指标
# --------------------------------------------------------------------------


def encode_anchors(anchors, model, preprocess, tokenizer, device, batch_size=64):
    """一次前向拿到 head 与 raw 两套逐层特征（共享同一模型）。"""
    from layerwise_drift import CLIPExtractor

    out = {}
    for mode in ("head", "raw"):
        ex = CLIPExtractor(model_name=MODEL_NAME, readout=mode, pool="token",
                           model=model, preprocess=preprocess,
                           tokenizer=tokenizer, device=device, verbose=False)
        out[mode] = ex.snapshot(anchors, batch_size=batch_size)
        ex.close()
    return out["head"], out["raw"]


def measure(snap_head, snap_raw, eval_idx, aligners, ref, thr,
            fit_idx=None) -> dict:
    """一个检查点的全部读数。

    ``ref`` 是 t0 的参考量：{X0, Y0, C0, L}。
    ``aligners`` 是 t0 拟合后**冻结**的每层 CCA 映射。
    """
    from layer_alignment import retrieval_metrics

    L = len(snap_head)
    d_xx, d_yy, d_xy = [], [], []
    er_x, er_y, selfr = [], [], []
    for l in range(L):
        Xh, Yh = snap_head[l]
        Xr, Yr = snap_raw[l]
        Xe, Ye = Xr[eval_idx], Yr[eval_idx]
        selfr.append(self_retrieval_accuracy(Xh[eval_idx], Yh[eval_idx]))
        er_x.append(effective_rank(Xe))
        er_y.append(effective_rank(Ye))

        # 单模态剖面漂移（各塔自己的空间里就有定义，不需要任何映射）
        d_xx.append(profile_drift(cosine_profile(ref["X0"][l], ref["X0"][l]),
                                  cosine_profile(Xe, Xe)))
        d_yy.append(profile_drift(cosine_profile(ref["Y0"][l], ref["Y0"][l]),
                                  cosine_profile(Ye, Ye)))

        # 跨模态：投到 t0 冻结的 CCA 基上再比剖面
        a = aligners[l]
        Xp, Yp = a.transform(X=Xe), a.transform(Y=Ye)
        d_xy.append(profile_drift(ref["C0"][l], cosine_profile(Xp, Yp)))

    bench = retrieval_metrics(*snap_head[L - 1])
    return {
        "d_xx": d_xx, "d_yy": d_yy, "d_xy": d_xy,
        "self_retrieval": selfr, "erank_vis": er_x, "erank_txt": er_y,
        "r1_i2t": bench["i2t_R@1"], "r5_i2t": bench["i2t_R@5"],
        "r1_t2i": bench["t2i_R@1"], "r5_t2i": bench["t2i_R@5"],
        "d_xx_mean": float(np.mean(d_xx)), "d_yy_mean": float(np.mean(d_yy)),
        "d_xy_mean": float(np.mean(d_xy)),
        "d_xy_reliable_mean": float(np.mean([d_xy[l] for l in range(L)
                                             if selfr[l] > thr])) if any(
            s > thr for s in selfr) else float("nan"),
        "n_layers_above_thr": int(sum(s > thr for s in selfr)),
        "self_retrieval_last": selfr[-1],
    }


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def save_step_feats(feat_dir: str, tag: str, step: int,
                    snap_head, snap_raw) -> str:
    """把某检查点的**全部锚点逐层特征**落盘。

    为什么要存：漂移读数的解释依赖大量离线诊断
    （空映射对照、免映射的二阶剖面、不同的门控定义），
    每次诊断都重跑一遍 15 分钟的微调是不可接受的。
    每步约 5 MB，15 步约 77 MB。
    """
    os.makedirs(feat_dir, exist_ok=True)
    p = os.path.join(feat_dir, f"{tag}_step{step:05d}.npz")
    d = {}
    for l, (X, Y) in snap_raw.items():
        d[f"vis_{l}"], d[f"txt_{l}"] = X, Y
    for l, (X, Y) in snap_head.items():
        d[f"hvis_{l}"], d[f"htxt_{l}"] = X, Y
    np.savez_compressed(p, **d)
    return p


def load_step_feats(feat_dir: str, tag: str, step: int):
    """返回 ``(head_snap, raw_snap)``，与 ``save_step_feats`` 对称。"""
    p = os.path.join(feat_dir, f"{tag}_step{step:05d}.npz")
    z = np.load(p)
    layers = sorted({int(k.split("_")[1]) for k in z.files if k.startswith("vis_")})
    head = {l: (z[f"hvis_{l}"], z[f"htxt_{l}"]) for l in layers}
    raw = {l: (z[f"vis_{l}"], z[f"txt_{l}"]) for l in layers}
    return head, raw


def run(anchor_dir: str = ANCHOR_DIR, train_dir: str = TRAIN_DIR,
        epochs: int = 20, batch_size: int = 48, lr: float = 1e-4,
        ckpt_every: int = 40, noise: float = 0.0, seed: int = 20260926,
        n_fit: int = 500, tag: str = "", save_feats: bool = True,
        verbose: bool = True, shuffle_image: bool = False,
        full_finetune: bool = False, nc_method: str = ""):
    import torch
    import open_clip
    from anchor_data import load as load_anchor
    from layer_alignment import LinearCCA
    from layerwise_drift import ensure_hf_endpoint

    ensure_hf_endpoint(verbose=False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(RESULT_DIR, exist_ok=True)

    print("=" * 92)
    _side = "图像侧打乱" if shuffle_image else "文本侧打乱"
    print(f"微调轨迹上的漂移测量　（噪声关联注入 {noise:.0%}，{_side}）"
          if noise else "微调轨迹上的漂移测量　（干净对应）")
    if nc_method:
        print(f"[nc] 单模型还原基线 nc_method={nc_method!r}"
              f"（预注册见 notes/27；无辅助选择/置信度网络）")
    print("=" * 92)

    anchors, man = load_anchor(anchor_dir)
    n = len(anchors)
    print(f"\n锚点集 {man['dataset']}:{man['split']}  n={n}  "
          f"content_hash {man['content_hash'][:20]}…")
    images, caps, tman = build_pairs(train_dir, verbose=verbose)

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    if full_finetune:
        # 全参微调：两个塔 + logit_scale 全部可训练，**不装 LoRA**。
        # t0 参考系仍是预训练权重本身（train() 一步都不走），所以 t0 的
        # D_XY 与 LoRA 跑法一样严格为 0；两种跑法只差"哪些参数在动"。
        for p in model.parameters():
            p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
        n_par = sum(p.numel() for p in params)
        print(f"[fullft] 可训练参数 {n_par:,}（全参微调，无 LoRA）")
    else:
        apply_lora(model, r=8, alpha=16, verbose=verbose)
        params = lora_parameters(model) + [model.logit_scale]
        n_par = sum(p.numel() for p in params)
        print(f"[lora] 可训练参数 {n_par:,}")

    # ---- 划分与 t0 参考系 ----
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    fit_idx = np.sort(perm[:n_fit])
    ev_idx = np.sort(perm[n_fit:])
    thr = 5.0 / len(ev_idx)
    print(f"[protocol] 拟合 {len(fit_idx)} / 评估 {len(ev_idx)} 对；"
          f"守卫阈值 5×随机 = {thr:.4f}")

    @torch.no_grad()
    def snap():
        model.eval()
        return encode_anchors(anchors, model, preprocess, tokenizer, device)

    print("\n[t0] 编码锚点、拟合冻结 CCA 基 …")
    h0, r0 = snap()
    if save_feats:
        fp = save_step_feats(FEAT_DIR, tag or f"noise{int(noise * 100)}", 0, h0, r0)
        print(f"[feat] t0 锚点特征落盘 {os.path.basename(fp)}")
    aligners = {}
    for l in range(len(r0)):
        aligners[l] = LinearCCA(n_components=CCA_K, ridge=CCA_RIDGE,
                                standardize=True).fit(r0[l][0][fit_idx],
                                                      r0[l][1][fit_idx])
    ref = {
        "X0": {l: r0[l][0][ev_idx] for l in r0},
        "Y0": {l: r0[l][1][ev_idx] for l in r0},
        "C0": {l: cosine_profile(aligners[l].transform(X=r0[l][0][ev_idx]),
                                 aligners[l].transform(Y=r0[l][1][ev_idx]))
               for l in r0},
        "L": len(r0),
    }
    traj = [dict(step=0, epoch=0.0, **measure(h0, r0, ev_idx, aligners, ref, thr))]
    print(_fmt_row(traj[0]))

    # ---- 训练 ----
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    n_img = len(images)
    steps_per_epoch = max(1, n_img // batch_size)
    total = epochs * steps_per_epoch
    cap_rng = np.random.default_rng(seed + 1)

    step = 0
    t_start = time.time()
    for ep in range(epochs):
        order = np.random.permutation(n_img)
        for b in range(steps_per_epoch):
            idx = order[b * batch_size:(b + 1) * batch_size]
            if len(idx) < 8:
                continue
            imgs = [images[int(i)] for i in idx]
            # 每张图随机取一条 caption
            txts = [caps[int(i)][int(cap_rng.integers(len(caps[int(i)])))] for i in idx]
            if noise > 0:
                # DECL / CRCL 协议：以概率 noise 把配对联接打断成"错配"。
                #   shuffle_image=False（默认、历史行为）：换 caption，图不动
                #   shuffle_image=True ：换 image，caption 不动
                # hit 与 src 一律在分支**之前**抽取，顺序与从前完全一致 ⇒
                # 默认路径的随机数消耗逐位不变，历史结果仍可复现。
                hit = cap_rng.random(len(idx)) < noise
                src = cap_rng.permutation(len(idx))
                if shuffle_image:
                    imgs = [imgs[int(src[k])] if hit[k] else imgs[k]
                            for k in range(len(idx))]
                else:
                    txts = [txts[int(src[k])] if hit[k] else txts[k]
                            for k in range(len(idx))]

            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                xi = torch.stack([preprocess(im) for im in imgs]).to(device)
                ti = tokenizer(txts).to(device)
                fi = model.encode_image(xi).float()
                ft = model.encode_text(ti).float()
                fi = fi / fi.norm(dim=-1, keepdim=True)
                ft = ft / ft.norm(dim=-1, keepdim=True)
                lg = model.logit_scale.exp().clamp(max=100.0) * fi @ ft.t()
                lab = torch.arange(len(idx), device=device)
                if nc_method:
                    loss, _nc_info = nc_loss(lg, nc_method, noise)
                else:
                    # 原版对称 InfoNCE —— 不传 --nc-method 时逐位不变
                    loss = 0.5 * (torch.nn.functional.cross_entropy(lg, lab)
                                  + torch.nn.functional.cross_entropy(lg.t(), lab))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1

            if step % ckpt_every == 0 or step == total:
                with torch.no_grad():
                    hc, rc = snap()
                if save_feats:
                    save_step_feats(FEAT_DIR, tag or f"noise{int(noise * 100)}",
                                    step, hc, rc)
                row = dict(step=step, epoch=round(step / steps_per_epoch, 2),
                           loss=float(loss.detach()), noise=noise,
                           **measure(hc, rc, ev_idx, aligners, ref, thr))
                traj.append(row)
                if verbose:
                    print(_fmt_row(row))

    # ---- 逐层明细 ----
    print(f"\n{'=' * 92}\n逐层剖面漂移 $\\mathcal D^{{XY}}$ 随步数（{len(traj)} 个检查点）")
    print(f"{'=' * 92}")
    hdr = f"{'步':>6}" + "".join(f"{l:>8}" for l in range(ref["L"]))
    print(hdr)
    print("-" * len(hdr))
    for row in traj:
        print(f"{row['step']:>6}" + "".join(f"{v:>8.4f}" for v in row["d_xy"]))
    print("-" * len(hdr))
    print(f"（{'-' * 0}仅最后一列/几列应当可解释：守卫显示 "
          f"t0 时通过 {traj[0]['n_layers_above_thr']}/{ref['L']} 层）")

    out = {
        "tag": tag or f"noise{int(noise * 100)}",
        "config": {"model": MODEL_NAME, "pretrained": PRETRAINED,
                   "epochs": epochs, "batch_size": batch_size, "lr": lr,
                   "ckpt_every": ckpt_every, "noise": noise, "seed": seed,
                   "shuffle_image": bool(shuffle_image),
                   "full_finetune": bool(full_finetune),
                   "nc_method": nc_method,
                   "lora_r": 0 if full_finetune else 8,
                   "lora_alpha": 0 if full_finetune else 16, "cca_k": CCA_K,
                   "cca_ridge": CCA_RIDGE, "n_fit": int(len(fit_idx)),
                   "n_eval": int(len(ev_idx)), "thr": thr},
        "anchor": {"dataset": man["dataset"], "split": man["split"], "n": n,
                   "content_hash": man["content_hash"]},
        "train": {"dataset": tman["dataset"], "split": tman["split"],
                  "n_images": len(images), "anchor_overlap": tman["anchor_overlap"]},
        "n_trainable_params": n_par,
        "trajectory": traj,
        "seconds": round(time.time() - t_start, 1),
    }
    p = os.path.join(RESULT_DIR, f"trajectory_{out['tag']}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {p}")

    _verdict(traj, ref["L"])
    return out


def _fmt_row(r):
    return (f"  step {r['step']:>4}  ep {r['epoch']:>5.1f}  "
            f"R@1(i2t) {r['r1_i2t']:.3f}  R@1(t2i) {r['r1_t2i']:.3f}  │ "
            f"D_XY {r['d_xy_mean']:.4f}  D_XX {r['d_xx_mean']:.4f}  "
            f"D_YY {r['d_yy_mean']:.4f}  │ 自检索 {r['self_retrieval_last']:.3f}  "
            f"可解释层 {r['n_layers_above_thr']}")


def _verdict(traj, L):
    print(f"\n{'=' * 92}\n判定\n{'=' * 92}")
    d0, d1 = traj[0], traj[-1]
    ratio = ("∞" if d0["d_xy_mean"] < 1e-9
             else f"{d1['d_xy_mean'] / d0['d_xy_mean']:.1f}×")
    print(f"1) 漂移是否被连续测出：D_XY {d0['d_xy_mean']:.5f} → "
          f"{d1['d_xy_mean']:.4f}（{ratio}）")
    # 只对"整步"检查点判单调：末尾那次不足一步的检查点会带来纯噪声的回落
    step0 = traj[1]["step"] if len(traj) > 1 else 1
    core = [r for r in traj if r["step"] % step0 == 0] or traj
    mono = all(core[i + 1]["d_xy_mean"] >= core[i]["d_xy_mean"] - 1e-6
               for i in range(len(core) - 1))
    print(f"   t0 的 D_XY = {d0['d_xy_mean']:.5f}（LoRA 的 B=0 初始化 ⇒ 应为 ~0）")
    print(f"   整步检查点上单调不降：{mono}（共 {len(core)} 个）")
    print(f"2) 标准指标：R@1(i2t) {d0['r1_i2t']:.3f} → {d1['r1_i2t']:.3f}，"
          f"R@1(t2i) {d0['r1_t2i']:.3f} → {d1['r1_t2i']:.3f}")
    # 找"漂移已显著但 R@1 尚未明显变化"的最早检查点
    early = None
    for r in core:
        if r["d_xy_mean"] > 0.05 and abs(r["r1_i2t"] - d0["r1_i2t"]) < 0.02:
            early = r
            break
    if early is not None:
        print(f"3) **阈值定律在真实轨迹上体现**：step {early['step']} 时 "
              f"D_XY 已达 {early['d_xy_mean']:.4f}，而 R@1(i2t) 仅 "
              f"{early['r1_i2t']:.3f}（t0 为 {d0['r1_i2t']:.3f}，变化 < 0.02）。")
        print(f"   ⇒ 分布型漂移读数早于极值型检索指标报警。")
    else:
        print("3) 未找到「漂移大而 R@1 未动」的检查点：")
        print("   该轨迹上两者同步变化，阈值定律在此配置下不显现。"
              "可减小 ckpt_every 或加大 noise 再看。")
    print(f"4) 守卫：自检索 {d0['self_retrieval_last']:.3f} → "
          f"{d1['self_retrieval_last']:.3f}；"
          f"可解释层数 {d0['n_layers_above_thr']}/{L} → "
          f"{d1['n_layers_above_thr']}/{L}")
    if d1["self_retrieval_last"] < d0["self_retrieval_last"] - 0.05:
        print("   ⚠ 守卫下降：末层对齐变差，此时漂移读数的解释需更谨慎"
              "（读数大可能来自坍缩而非语义改变）。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", default=ANCHOR_DIR)
    ap.add_argument("--train", default=TRAIN_DIR)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ckpt-every", type=int, default=40)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20260926)
    ap.add_argument("--tag", default="")
    ap.add_argument("--shuffle-image", action="store_true",
                    help="把噪声注入打到图像侧（换 image）而不是文本侧"
                         "（默认换 caption）")
    ap.add_argument("--full-finetune", action="store_true",
                    help="全参微调（两个塔 + logit_scale 全部可训练，不装 LoRA）；"
                         "默认仍是 LoRA r=8 / alpha=16")
    ap.add_argument("--no-feat", action="store_true",
                    help="不落盘逐检查点锚点特征（省 77 MB，但无法做离线诊断）")
    ap.add_argument("--nc-method", default="", choices=list(NC_METHODS),
                    help="noisy-correspondence 基线的单模型还原（T2）："
                         "留空 = 原版对称 InfoNCE（逐位不变）；"
                         "ncr = NCR divide-and-rectify；bicro = BiCro 双向一致性软标签")
    a = ap.parse_args()
    run(a.anchor, a.train, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
        ckpt_every=a.ckpt_every, noise=a.noise, seed=a.seed, tag=a.tag,
        save_feats=not a.no_feat, shuffle_image=a.shuffle_image,
        full_finetune=a.full_finetune, nc_method=a.nc_method)
