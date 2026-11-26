"""
g6_localize_L.py
================
G6 的**跨深度扩展**：ViT-L/14（note 18 §8 的设计，判据同样在运行前写定）。

为什么需要独立脚本而不是给 `g6_localize.py` 加参数
--------------------------------------------------
1. **两塔层数不等**：视觉 **24** 层、文本 **12** 层。B/32 里 `_snap()` 假定两塔同长，
   24 层上直接沿用会**废掉一半深度**——正好把要检验的累积效应测没。
2. **LoRA 必须只挂视觉塔**（§8.3）：否则 24 层的"文本塔配平"问题又冒出来。
3. 于是本脚本把 `cca`（双塔，0–11）与三件**单塔**仪器（0–23）分开处理，
   并为"文本塔被冻结"这件事配两条**阳性对照**。

五条剖面（每条自带层数，阈值也按各自长度算）
------------------------------------------
| 键 | 层范围 | 性质 | 角色 |
|---|---|---|---|
| `cca` | 0–11 | 双塔：投 $t_0$ 冻结 CCA 基后比剖面 | 主仪器（跨模态） |
| `ckavis` | **0–23** | 单塔 checkpoint-CKA $1-\\mathrm{CKA}(H^{t_0}_l,H^{t_1}_l)$ | **主仪器（VLA-Trace 的第二件）** |
| `dxx` | **0–23** | 单塔 within-modal Gram 剖面漂移 $\\mathcal D^{XX}$ | 主仪器（轨迹实验现成的量） |
| `ckatxt` | 0–11 | 单塔 checkpoint-CKA（文本） | **阳性对照：文本冻结 ⇒ 必须 ≈0** |
| `dyy` | 0–11 | 单塔 within-modal Gram 漂移（文本） | 同上 |

`ckatxt`/`dyy` 的作用：它们把"零漂移"变成一个**实测的地板**，
而不是一个假设——若 `clean` 档下它们不≈0，说明"只注视觉塔"没做干净，整档读数作废。

有方向的预测（note 18 §8.4，可被证伪）
------------------------------------
24 层上累积前锋应更靠后/更宽 ⇒ **分布式档失效应更彻底，局部档应仍然精确**。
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
ANCHOR_DIR = os.path.join(ROOT, "data", "anchor_cub5794")
TRAIN_DIR = os.path.join(ROOT, "data", "train_cub3000")

MODEL_NAME = "ViT-L-14"
PRETRAINED = "openai"
SPLIT_SEED = 20261002
N_VAL = 600
# 剖面名 → 该剖面所在的塔（用于取层数）
PROFILES = ("cca", "ckavis", "dxx", "ckatxt", "dyy")


# --------------------------------------------------------------------------
# LoRA：**只挂视觉塔**
# --------------------------------------------------------------------------


def apply_lora_visual(model, layers=None, r: int = 8, alpha: int = 16,
                      verbose: bool = True) -> list:
    """只在**视觉塔** ``resblocks[i]``（$i\\in$``layers``）内的 MLP 上挂 LoRA。

    文本塔**完全冻结**：这样 L/14 上"文本塔 12 层 vs 视觉塔 24 层"的配平问题
    不存在，且 `ckatxt`/`dyy` 成为零漂移的**实测地板**。
    """
    import torch.nn as nn
    from train_trajectory import LoRALinear

    want = None if layers is None else set(int(i) for i in layers)
    wrapped = []

    for i, blk in enumerate(model.visual.transformer.resblocks):
        if want is not None and i not in want:
            continue
        stack = [(blk, "")]
        while stack:
            mod, pre = stack.pop()
            for name, child in list(mod.named_children()):
                full = f"{pre}.{name}" if pre else name
                if name in ("c_fc", "c_proj") and isinstance(child, nn.Linear):
                    setattr(mod, name, LoRALinear.wrap(child, r, alpha))
                    wrapped.append(f"visual.{i}.{full}")
                else:
                    stack.append((child, full))
    if verbose:
        which = "全部层" if want is None else f"层 {sorted(want)}"
        print(f"[lora] 视觉塔 {which}：替换 {len(wrapped)} 个 MLP 线性层"
              f"（文本塔冻结）")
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
    groups: dict = {}
    for n, p in model.named_parameters():
        if not n.endswith((".A", ".B")):
            continue
        l = layer_of_param(n)
        mult = float(boosts.get(l, 1.0)) if l is not None else 1.0
        groups.setdefault(mult, []).append(p)
    return [{"params": ps, "lr": base_lr * m} for m, ps in sorted(groups.items())]


# --------------------------------------------------------------------------
# 剖面
# --------------------------------------------------------------------------


def _gram(Z):
    from driftmetrics import cosine_profile
    return cosine_profile(Z, Z)


def profiles_all(Va, Ta, Vb, Tb, aligners, n_pair: int):
    """返回 {剖面名: (L,) ndarray}。``V*`` 是 (N, 24, D)，``T*`` 是 (N, 12, D)。"""
    from driftmetrics import cka_linear, profile_drift
    from layer_alignment import layerwise_cca_drift

    out = {}
    nv, nt = Va.shape[1], Ta.shape[1]

    # 双塔：只在两塔都存在的层上（L/14: 0–11）
    pair = {l: (Va[:, l, :], Ta[:, l, :]) for l in range(n_pair)}
    pair_b = {l: (Vb[:, l, :], Tb[:, l, :]) for l in range(n_pair)}
    out["cca"] = np.asarray(
        layerwise_cca_drift(pair, pair_b, aligners), float)

    # 单塔：视觉 0–23
    out["ckavis"] = np.array([
        1.0 - float(cka_linear(Va[:, l, :], Vb[:, l, :])) for l in range(nv)])
    out["dxx"] = np.array([
        profile_drift(_gram(Va[:, l, :]), _gram(Vb[:, l, :])) for l in range(nv)])

    # 阳性对照：文本塔冻结 ⇒ 这两条必须 ≈0
    out["ckatxt"] = np.array([
        1.0 - float(cka_linear(Ta[:, l, :], Tb[:, l, :])) for l in range(nt)])
    out["dyy"] = np.array([
        profile_drift(_gram(Ta[:, l, :]), _gram(Tb[:, l, :])) for l in range(nt)])
    return out


def onset(prof, thr):
    hit = np.where(np.asarray(prof, float) > np.asarray(thr, float))[0]
    return int(hit[0]) if len(hit) else None


def load_null(tags, keys=PROFILES):
    out = {}
    for t in tags:
        p = os.path.join(RESULT_DIR, f"g6_{t}.json")
        if not os.path.exists(p):
            raise SystemExit(f"缺参照运行 {p}")
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        out[t] = {k: np.asarray(d["metrics"][k]["profile"], float)
                  for k in keys}
    return out


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def run(layers, boost, tag, condition, epochs: int = 2, micro_batch: int = 16,
        accum: int = 3, lr: float = 1e-4, seed: int = SPLIT_SEED,
        n_anchor: int = 3000, null_tags=None, truth_override=None,
        snap_batch: int = 16, verbose: bool = True):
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
    print(f"G6-L/14 定位　condition={condition}　视觉层="
          f"{'全部' if layers is None else layers}　boost={boost}　seed={seed}")
    print("=" * 96)

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    ex = CLIPExtractor(model_name=MODEL_NAME, readout="raw", pool="token",
                       model=model, preprocess=preprocess,
                       tokenizer=tokenizer, device=device, detach=False,
                       verbose=False)
    nv, nt = ex.n_vis, ex.n_txt
    n_pair = min(nv, nt)
    print(f"视觉塔 {nv} 层　文本塔 {nt} 层　双塔配对层 0–{n_pair - 1}"
          f"　锚点 {len(aimgs)}　训练 {len(tr_idx)}　验证 {len(va_idx)}"
          f"　micro={micro_batch}×accum={accum}　真值={truth}")
    t_start = time.time()

    def snapshot():
        model.eval()
        with torch.no_grad():
            return pooled_layers(ex, model, preprocess, tokenizer,
                                 aimgs, atxts, device, batch_size=snap_batch)

    def retrieval(idx):
        model.eval()
        ex.readout_mode = "head"
        with torch.no_grad():
            V, T = pooled_layers(ex, model, preprocess, tokenizer,
                                 [imgs[int(i)] for i in idx],
                                 [txts[int(i)] for i in idx], device,
                                 batch_size=snap_batch)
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
    print(f"[t0] 用时 {time.time() - t_start:.0f}s　"
          f"V0 {V0.shape} {V0.nbytes / 1e6:.0f}MB")

    if layers is None and not boost:
        print("[train] 跳过（无漂移对照）")
    else:
        apply_lora_visual(model, layers=layers, r=8, alpha=16, verbose=True)
        if boost:
            groups = lora_param_groups(model, lr, boost)
            print(f"[train] 分层学习率乘子 {boost}；参数组 {len(groups)} 个")
            opt = torch.optim.AdamW(groups)
        else:
            opt = torch.optim.AdamW(lora_parameters(model), lr=lr)
        eff = micro_batch * accum
        steps = max(1, len(tr_idx) // eff)
        for ep in range(epochs):
            order = np.random.permutation(len(tr_idx))
            for b in range(steps):
                model.train()
                opt.zero_grad(set_to_none=True)
                for g in range(accum):
                    sl = order[(b * accum + g) * micro_batch:
                               (b * accum + g + 1) * micro_batch]
                    if len(sl) < 4:
                        continue
                    gidx = tr_idx[sl]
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
                    (loss / accum).backward()
                torch.nn.utils.clip_grad_norm_(lora_parameters(model), 1.0)
                opt.step()
            print(f"  epoch {ep + 1}/{epochs} 完成　用时 {time.time() - t_start:.0f}s")

    val1 = retrieval(va_idx)
    print(f"\n[t1] 验证集检索：{val1}")
    print("[t1] 编码锚点特征…")
    V1, T1 = snapshot()
    ex.close()

    # ---- 参考 CCA 基：只在 t0 拟合一次，两塔配对层共用 ----
    g = np.random.default_rng(20261003).permutation(len(aimgs))
    n_fit = min(2000, len(aimgs) // 2)
    fit_idx, ev_idx = np.sort(g[:n_fit]), np.sort(g[n_fit:])
    print(f"[ref] CCA 在 t0 的 {len(fit_idx)} 个锚点上拟合，"
          f"剖面在 {len(ev_idx)} 个上算")
    aligners = {l: LinearCCA(n_components=64, ridge=10.0, standardize=True)
                .fit(V0[fit_idx, l, :], T0[fit_idx, l, :]) for l in range(n_pair)}

    pro = profiles_all(V0[ev_idx], T0[ev_idx], V1[ev_idx], T1[ev_idx],
                       aligners, n_pair)

    nulls = load_null(null_tags) if null_tags else {}
    if nulls:
        print(f"[null] 参照运行 {null_tags}（H0 = 无局部起源）")
    else:
        print("[null] 未给参照：阈值取 1e-6（仅适用于参照本身为'无漂移'的检验）")

    res = {}
    for k in PROFILES:
        prof = pro[k]
        if nulls:
            reps = np.array([nulls[t][k] for t in null_tags])
            mu = reps.mean(0)
            sd = reps.std(0, ddof=1) if len(reps) > 1 else np.zeros_like(mu)
            thr = mu + 3.0 * sd
        else:
            mu, sd = np.zeros_like(prof), np.zeros_like(prof)
            thr = np.full_like(prof, 1e-6)
        on = onset(prof, thr)
        am = int(np.argmax(prof))
        hit = (truth is not None and on is not None
               and truth[0] <= on <= truth[1])
        res[k] = {"profile": prof.tolist(), "thr": thr.tolist(),
                  "null_mean": mu.tolist(), "null_sd": sd.tolist(),
                  "onset": on, "argmax": am, "hit": bool(hit),
                  "n_layers": int(len(prof))}
        print(f"[{k}] 剖面  " + " ".join(f"{v:.4f}" for v in prof))
        print(f"[{k}] onset={on} argmax={am} 真值={truth} 命中={hit}"
              f"（{len(prof)} 层）")

    out = {"tag": tag, "condition": condition, "seed": seed, "model": MODEL_NAME,
           "n_vis": nv, "n_txt": nt, "n_pair": n_pair,
           "layers": None if layers is None else sorted(int(x) for x in layers),
           "boost": ({str(k): v for k, v in boost.items()} if boost else None),
           "n_anchor": int(len(aimgs)), "n_eval": int(len(ev_idx)),
           "epochs": epochs, "micro_batch": micro_batch, "accum": accum,
           "truth_range": truth, "null_tags": list(null_tags or []),
           "val_t0": val0, "val_t1": val1, "metrics": res,
           "seconds": round(time.time() - t_start, 1)}
    p = os.path.join(RESULT_DIR, f"g6L_{tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {p}　总用时 {out['seconds']}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all",
                    help="视觉塔层号（逗号分隔）；'all'=全部 24 层（uniform/bg）；"
                         "'none'=不训练。不要传空串")
    ap.add_argument("--boost", default="", help="形如 '2:3.0,3:3.0'")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--n-anchor", type=int, default=3000)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=3)
    ap.add_argument("--snap-batch", type=int, default=16)
    ap.add_argument("--null-json", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--truth", default="")
    ap.add_argument("--cond", default="")
    a = ap.parse_args()

    NV = 24
    if a.layers == "none":
        L_, cond = None, "no-drift"
    elif a.layers in ("all", ""):
        L_, cond = list(range(NV)), "uniform"
    else:
        L_, cond = [int(x) for x in a.layers.split(",") if x != ""], "clean"
    B = None
    if a.boost:
        B = {int(k): float(v) for k, v in
             (kv.split(":") for kv in a.boost.split(","))}
        if L_ == list(range(NV)):
            cond = "bg"
    NT = [t for t in a.null_json.split(",") if t] or None
    TO = None
    if a.truth:
        lo, hi = a.truth.split("-")
        TO = (int(lo), int(hi))
    if a.cond:
        cond = a.cond
    run(L_, B, a.tag, cond, epochs=a.epochs, seed=a.seed, n_anchor=a.n_anchor,
        micro_batch=a.micro_batch, accum=a.accum, snap_batch=a.snap_batch,
        null_tags=NT, truth_override=TO)
