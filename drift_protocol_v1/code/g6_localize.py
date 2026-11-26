"""
g6_localize.py
==============
G6：**真实模型上的逐层定位命中率**（按 `17_两篇新文献的影响评估.md` §3 改设计）。

要回答的问题
------------
C3 声称"从**测量**做层定位"。本脚本在真实 CLIP 上做**已知注入 + 命中率检验**：

* **注入**：把 LoRA 限制在**层区间** $[l^\*, l^\*+w-1]$（或按层给不同学习率），
  训练若干步 ⇒ 得到一个**已知的漂移起源区间**。
* **测量**：在锚点集上比较 $t_0$ 与 $t_1$ 的逐层剖面，共**两条**：
  - **A `cca`**：冻结 $t_0$ CCA 基下的跨模态剖面漂移（`layerwise_cca_drift`）
  - **B `cka`**：checkpoint-drift CKA，$1-\mathrm{CKA}(H^{0}_l, H^{1}_l)$，
    两个塔各算一次（VLA-Trace 用的正是这条）
* **判定**：**onset 规则**（第一个越过阈值的层）是否命中 $l^\*$；
  同时报 argmax 作为对照（合成上 argmax 命中率 0.0%）。

三条从文献来的设计要点
----------------------
1. **窗口/区间**而非单层（VLA-Trace 的 3/5/7 层窗口思路）。
2. **两条剖面**都跑 onset，排除"是 CCA 的假象"。
3. **阈值自校准**：用 $t_0$ 锚点的**随机对半切分**估计"零漂移"剖面分布，
   阈值取 $z\\sigma$。与 C2 的配对打乱基线同一哲学——噪声地板由数据自身给出。

   > 只保留 `cca` 与 `cka` 两条：`spectrum`（典型相关谱变化）需要为每个
   > 对半切分各自重算配对打乱基线，代价约 600 次 CCA 拟合，且统计量会随之改变，
   > 阈值与剖面不同源。**故 G6 只用两条不需要逐次重拟合的剖面。**

两种注入条件
------------
* ``clean``：LoRA 只在目标区间 ⇒ 其下的层**因果上不可能变**（真值恰为 0），
  onset 应精确命中 $l^\*$。这是**测量有效性的下界检验**。
* ``bg``：全层都加 LoRA，但目标区间学习率更大 ⇒ 到处都有漂移，
  onset 必须找到**增量**起点。更接近真实微调，也是对 C1 累积论证的检验。

对照
----
* ``uniform``：全层同学习率 ⇒ 正确行为是**报告"无局部起源"**。
* ``no-drift``：不训练 ⇒ 不得产生任何 onset。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

ROOT = os.path.dirname(_HERE)
RESULT_DIR = os.path.join(ROOT, "results")
FEAT_DIR = os.path.join(ROOT, "data", "g6_feats")
ANCHOR_DIR = os.path.join(ROOT, "data", "anchor_cub5794")
TRAIN_DIR = os.path.join(ROOT, "data", "train_cub3000")

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
SPLIT_SEED = 20261002
N_VAL = 600
METRICS = ("cca", "cka")


# --------------------------------------------------------------------------
# 限定层范围的 LoRA
# --------------------------------------------------------------------------


def apply_lora_range(model, layers=None, r: int = 8, alpha: int = 16,
                     verbose: bool = True) -> list:
    """只在 ``resblocks[i]``（$i\\in$ ``layers``）内的 MLP 上挂 LoRA。

    ``layers=None`` ⇒ 全部层。层的索引在两个塔里都指 ``resblocks`` 的下标
    （视觉 12 层、文本 12 层，均为 ViT-B/32 的宽度）。
    """
    import torch.nn as nn
    from train_trajectory import LoRALinear

    want = None if layers is None else set(int(i) for i in layers)
    wrapped = []

    def walk(blocks, prefix):
        for i, blk in enumerate(blocks):
            if want is not None and i not in want:
                continue
            # 在 block 及其子模块里找 c_fc / c_proj（mlp 可能嵌一层）
            stack = [(blk, "")]
            while stack:
                mod, pre = stack.pop()
                for name, child in list(mod.named_children()):
                    full = f"{pre}.{name}" if pre else name
                    if name in ("c_fc", "c_proj") and isinstance(child, nn.Linear):
                        setattr(mod, name, LoRALinear.wrap(child, r, alpha))
                        wrapped.append(f"{prefix}.{i}.{full}")
                    else:
                        stack.append((child, full))

    walk(model.visual.transformer.resblocks, "visual")
    walk(model.transformer.resblocks, "transformer")
    if verbose:
        which = "全部层" if want is None else f"层 {sorted(want)}"
        print(f"[lora] {which}：替换 {len(wrapped)} 个 MLP 线性层")
    return wrapped


def layer_of_param(name: str):
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "resblocks" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return None
    return None


def lora_param_groups(model, base_lr: float, boosts: dict):
    """按层给 LoRA 参数不同学习率乘子（``bg`` 条件用）。"""
    groups: dict = {}
    for n, p in model.named_parameters():
        if not n.endswith((".A", ".B")):
            continue
        l = layer_of_param(n)
        mult = float(boosts.get(l, 1.0)) if l is not None else 1.0
        groups.setdefault(mult, []).append(p)
    return [{"params": ps, "lr": base_lr * m} for m, ps in sorted(groups.items())]


# --------------------------------------------------------------------------
# 剖面与 onset
# --------------------------------------------------------------------------


def _snap(V, T):
    return {l: (V[:, l, :], T[:, l, :]) for l in range(V.shape[1])}


def profile(metric: str, snap_a, snap_b, aligners=None):
    """返回 (L,) 的剖面。``cka`` 取两个塔的均值。"""
    from layer_alignment import layerwise_cca_drift
    from driftmetrics import cka_linear

    layers = sorted(snap_a)
    if metric == "cca":
        return np.asarray(layerwise_cca_drift(snap_a, snap_b, aligners), float)
    if metric == "cka":
        dv, dt = [], []
        for l in layers:
            V0, T0 = snap_a[l]
            V1, T1 = snap_b[l]
            dv.append(1.0 - float(cka_linear(V0, V1)))
            dt.append(1.0 - float(cka_linear(T0, T1)))
        return (np.array(dv) + np.array(dt)) / 2.0
    raise ValueError(metric)


def cka_towers(snap_a, snap_b):
    from driftmetrics import cka_linear
    dv, dt = [], []
    for l in sorted(snap_a):
        V0, T0 = snap_a[l]
        V1, T1 = snap_b[l]
        dv.append(1.0 - float(cka_linear(V0, V1)))
        dt.append(1.0 - float(cka_linear(T0, T1)))
    return np.array(dv), np.array(dt)


def onset(prof, thr):
    hit = np.where(np.asarray(prof, float) > np.asarray(thr, float))[0]
    return int(hit[0]) if len(hit) else None


def increment_onset(prof, thr):
    """逐层增量上的 onset（有背景漂移时用）。"""
    prof = np.asarray(prof, float)
    thr = np.asarray(thr, float)
    for i in range(len(prof) - 1):
        if prof[i + 1] - prof[i] > thr[i + 1]:
            return int(i + 1)
    return None


def load_null_profiles(tags):
    """从**参照运行**的 JSON 读出各 metric 的剖面，作为 H0 分布。

    为什么不能用锚点对半切分当零假设
    ---------------------------------
    剖面是在**同一批锚点**上比较 $t_0$ 与 $t_1$ 的，抽样噪声会抵消：
    模型没变时剖面**恰好为 0**。而两半不同锚点之间的剖面差约 0.34，
    量的是"不同样本集之间的剖面差异"，与我们要判定的量**不同源**。
    实测：锚点切分给出的阈值 cca≈0.336、cka≈0.87，而真实剖面量级是 $10^{-2}$——
    比阈值低一个数量级，onset 永远不会触发。

    ⇒ 零假设必须来自**无局部起源的条件**（全层均匀漂移 = ``uniform``），
    这与 C2 用配对打乱映射当基线是同一逻辑：**地板由 H0 条件给出**。
    """
    out = {}
    for t in tags:
        p = os.path.join(RESULT_DIR, f"g6_{t}.json")
        if not os.path.exists(p):
            raise SystemExit(f"缺参照运行 {p}")
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        out[t] = {m: np.asarray(d["metrics"][m]["profile"], float)
                  for m in METRICS}
    return out


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def run(layers, boost, tag, condition, epochs: int = 2, batch_size: int = 48,
        lr: float = 1e-4, seed: int = SPLIT_SEED, n_anchor: int = 5640,
        null_tags=None, truth_override=None, verbose: bool = True):
    import torch
    import open_clip
    import cub_data
    from layerwise_drift import CLIPExtractor, ensure_hf_endpoint
    from train_trajectory import lora_parameters
    from layer_alignment import LinearCCA
    from exp_m1 import pooled_layers

    ensure_hf_endpoint(verbose=False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(FEAT_DIR, exist_ok=True)

    a_split = cub_data.find_manifest(ANCHOR_DIR)
    t_split = cub_data.find_manifest(TRAIN_DIR)
    aimgs, atxts, alab, _, _ = cub_data.load(ANCHOR_DIR, a_split)
    imgs, txts, labs, _, _ = cub_data.load(TRAIN_DIR, t_split)
    if n_anchor and n_anchor < len(aimgs):
        sel = np.linspace(0, len(aimgs) - 1, n_anchor).astype(int)
        aimgs = [aimgs[i] for i in sel]
        atxts = [atxts[i] for i in sel]
        alab = np.asarray(alab)[sel]
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(imgs))
    va_idx, tr_idx = np.sort(perm[:N_VAL]), np.sort(perm[N_VAL:])

    truth = None if layers is None else (int(min(layers)), int(max(layers)))
    if truth_override is not None:
        truth = (int(truth_override[0]), int(truth_override[1]))
    print("=" * 96)
    print(f"G6 定位　condition={condition}　层="
          f"{'全部' if layers is None else layers}　boost={boost}　seed={seed}")
    print("=" * 96)
    print(f"锚点 {len(aimgs)}　训练 {len(tr_idx)}　验证 {len(va_idx)}　"
          f"epochs={epochs}　真值区间={truth}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    ex = CLIPExtractor(model_name=MODEL_NAME, readout="raw", pool="token",
                       model=model, preprocess=preprocess,
                       tokenizer=tokenizer, device=device, detach=False,
                       verbose=False)
    L = ex.n_vis
    t_start = time.time()

    def snapshot():
        model.eval()
        with torch.no_grad():
            return pooled_layers(ex, model, preprocess, tokenizer,
                                 aimgs, atxts, device)

    def retrieval(idx):
        """检索必须用 **head 读出**：raw 特征两塔维度不同（768/512），
        无法直接点积；head 才是模型投到共享空间后的真实输出。取**最后一层**。"""
        model.eval()
        ex.readout_mode = "head"
        with torch.no_grad():
            V, T = pooled_layers(ex, model, preprocess, tokenizer,
                                 [imgs[int(i)] for i in idx],
                                 [txts[int(i)] for i in idx], device)
        ex.readout_mode = "raw"
        V, T = V[:, -1, :], T[:, -1, :]
        top = (V @ T.T).argmax(1)
        n = len(idx)
        return {"r1_i2t": float(np.mean(top == np.arange(n))),
                "cls_acc": float(np.mean([labs[int(idx[top[k]])]
                                          == labs[int(idx[k])]
                                          for k in range(n)]))}

    val0 = retrieval(va_idx)
    print(f"\n[t0] 验证集检索：{val0}")
    print("[t0] 编码锚点特征…")
    V0, T0 = snapshot()

    if layers is None and not boost:
        print("[train] 跳过（无漂移对照）")
    else:
        apply_lora_range(model, layers=layers, r=8, alpha=16, verbose=True)
        if boost:
            groups = lora_param_groups(model, lr, boost)
            print(f"[train] 分层学习率乘子 {boost}；参数组 {len(groups)} 个")
            opt = torch.optim.AdamW(groups)
        else:
            opt = torch.optim.AdamW(lora_parameters(model), lr=lr)
        steps = max(1, len(tr_idx) // batch_size)
        for ep in range(epochs):
            order = np.random.permutation(len(tr_idx))
            for b in range(steps):
                sl = order[b * batch_size:(b + 1) * batch_size]
                if len(sl) < 8:
                    continue
                gidx = tr_idx[sl]
                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device == "cuda")):
                    xi = torch.stack([preprocess(im) for im in
                                      [imgs[int(i)] for i in gidx]]).to(device)
                    toks = tokenizer([txts[int(i)] for i in gidx]).to(device)
                    fi = model.encode_image(xi).float()
                    ft = model.encode_text(toks).float()
                    fi = fi / fi.norm(dim=-1, keepdim=True)
                    ft = ft / ft.norm(dim=-1, keepdim=True)
                    lg = model.logit_scale.exp().clamp(max=100.0) * fi @ ft.t()
                    lab = torch.arange(len(gidx), device=device)
                    loss = 0.5 * (
                        torch.nn.functional.cross_entropy(lg, lab)
                        + torch.nn.functional.cross_entropy(lg.t(), lab))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_parameters(model), 1.0)
                opt.step()

    val1 = retrieval(va_idx)
    print(f"\n[t1] 验证集检索：{val1}")
    print("[t1] 编码锚点特征…")
    V1, T1 = snapshot()
    ex.close()

    # ---- 参考 CCA 基：只在 t0 的 fit 划分上拟合一次 ----
    g = np.random.default_rng(20261003).permutation(len(aimgs))
    n_fit = min(2000, len(aimgs) // 2)
    fit_idx, ev_idx = np.sort(g[:n_fit]), np.sort(g[n_fit:])
    print(f"[ref] CCA 在 t0 的 {len(fit_idx)} 个锚点上拟合，"
          f"剖面在 {len(ev_idx)} 个上算")
    aligners = {l: LinearCCA(n_components=64, ridge=10.0, standardize=True)
                .fit(V0[fit_idx, l, :], T0[fit_idx, l, :]) for l in range(L)}

    s0 = _snap(V0[ev_idx], T0[ev_idx])
    s1 = _snap(V1[ev_idx], T1[ev_idx])

    # 阈值来自 H0 条件的参照运行（uniform = 无局部起源）
    nulls = load_null_profiles(null_tags) if null_tags else {}
    if nulls:
        print(f"[null] 参照运行 {null_tags}（H0 = 无局部起源）")
    else:
        print("[null] 未给参照：阈值取 1e-6（仅适用于参照本身为'无漂移'的检验）")

    res = {}
    for metric in METRICS:
        prof = profile(metric, s0, s1, aligners=aligners)
        if nulls:
            reps = np.array([nulls[t][metric] for t in null_tags])
            mu = reps.mean(0)
            sd = (reps.std(0, ddof=1) if len(reps) > 1
                  else np.zeros_like(mu))
            thr = mu + 3.0 * sd
        else:
            mu, sd = np.zeros_like(prof), np.zeros_like(prof)
            thr = np.full_like(prof, 1e-6)
        on, inc = onset(prof, thr), increment_onset(prof, thr)
        am = int(np.argmax(prof))
        hit = (truth is not None and on is not None and truth[0] <= on <= truth[1])
        hit_inc = (truth is not None and inc is not None
                   and truth[0] <= inc <= truth[1])
        res[metric] = {"profile": prof.tolist(), "thr": thr.tolist(),
                       "null_mean": mu.tolist(), "null_sd": sd.tolist(),
                       "onset": on, "increment_onset": inc, "argmax": am,
                       "hit": bool(hit), "hit_increment": bool(hit_inc)}
        print(f"\n[{metric}] 阈值  " + " ".join(f"{v:.4f}" for v in thr))
        print(f"[{metric}] 剖面  " + " ".join(f"{v:.4f}" for v in prof))
        print(f"[{metric}] onset={on} 增量onset={inc} argmax={am} "
              f"真值={truth} 命中={hit} 增量命中={hit_inc}")
    dv, dt = cka_towers(s0, s1)
    print("\n[cka] 视觉塔 " + " ".join(f"{v:.4f}" for v in dv))
    print("[cka] 文本塔 " + " ".join(f"{v:.4f}" for v in dt))

    out = {"tag": tag, "condition": condition, "seed": seed,
           "layers": None if layers is None else sorted(int(x) for x in layers),
           "boost": ({str(k): v for k, v in boost.items()} if boost else None),
           "n_anchor": int(len(aimgs)), "n_eval": int(len(ev_idx)),
           "epochs": epochs, "truth_range": truth,
           "null_tags": list(null_tags or []),
           "val_t0": val0, "val_t1": val1,
           "cka_vis": dv.tolist(), "cka_txt": dt.tolist(),
           "metrics": res, "seconds": round(time.time() - t_start, 1)}
    p = os.path.join(RESULT_DIR, f"g6_{tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {p}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all",
                    help="逗号分隔层号；'all'=全部层（uniform/bg 条件）；"
                         "'none'=不训练（无漂移对照）。"
                         "注意：不要传空串——PowerShell 会吞掉它")
    ap.add_argument("--boost", default="", help="形如 '2:3.0,3:3.0'")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--n-anchor", type=int, default=5640)
    ap.add_argument("--null-json", default="",
                    help="参照运行的 tag（逗号分隔）。uniform=无局部起源时作 H0；"
                         "留空则阈值取 1e-6（仅用于参照本身为无漂移的检验）")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--truth", default="",
                    help="真值区间覆盖，形如 '4-6'（bg 条件下真值是增强区间，"
                         "不是 LoRA 覆盖的全部层）")
    ap.add_argument("--cond", default="",
                    help="条件标签覆盖（用于把 ×10 的 uniform 参照与 ×1 的分开；"
                         "留空则按 layers/boost 自动推断）")
    a = ap.parse_args()

    if a.layers == "none":
        L_, cond = None, "no-drift"
    elif a.layers in ("all", ""):
        L_, cond = list(range(12)), "uniform"
    else:
        L_, cond = [int(x) for x in a.layers.split(",") if x != ""], "clean"
    B = None
    if a.boost:
        B = {int(k): float(v) for k, v in
             (kv.split(":") for kv in a.boost.split(","))}
        if L_ == list(range(12)):
            cond = "bg"
    NT = [t for t in a.null_json.split(",") if t] or None
    TO = None
    if a.truth:
        lo, hi = a.truth.split("-")
        TO = (int(lo), int(hi))
    if a.cond:
        cond = a.cond
    run(L_, B, a.tag, cond, epochs=a.epochs, seed=a.seed, n_anchor=a.n_anchor,
        null_tags=NT, truth_override=TO)
