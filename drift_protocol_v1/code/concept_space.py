"""
concept_space.py
================
**概念空间**漂移：用类名文本构成的概念锚点测逐概念漂移。

为什么换掉 `description`
-----------------------
`description` 是同一鸟种的**描述文本**，同类内部高度相似，
所以"类 c 的图像对全部文本的剖面"里，类内信号被全局变化淹没——
实测四种构造对污染类的 AUC 全部 0.48–0.53，扩样 3× 也不动
（见 `11_EXP-M1_结果与前提否证.md`）。

**类名文本** （200 个鸟种名）则是**互相区分**的 200 个概念锚点，
给出一个直接、可解释的读数："这张图看起来像哪一（几）种鸟"。

两个关键好处
------------
1. **不需要 CCA**。概念锚点本身就是文本，与图像经同一个读出头投到同一空间，
   相似度**天然有定义**。因此没有 $d>n$ 的容量地板，也不需要门控
   （改用零样本类准确率作有效性检查，一个更直接的自检量）。
2. **天生分概念**。剖面直接是 $n\times 200$，第 $c$ 列就是"全部图像对概念 $c$ 的响应"。

冻结约定
--------
按 note 09 原始设计："用**冻结的**文本端编码概念词构成概念空间"。
本模块在 $t_0$ 上用预训练文本端算好 $T^{\text{concept}}$ 并**冻结**；
头读出（`ln_post`/`proj`、`ln_final`/`text_projection`）也不参与训练，同样冻结。
于是 $C_{l,t}=\hat V_{l,t}\,\hat T^{\text{concept}\top}_l$ 是**图像塔漂移的纯函数**。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
FEAT_DIR = os.path.join(ROOT, "data", "expm1_feats")
RESULT_DIR = os.path.join(ROOT, "results")
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
EPS_LN = 1e-5


# --------------------------------------------------------------------------
# 冻结的头读出（numpy 复刻 torch 的 ln + proj，避免再加载模型）
# --------------------------------------------------------------------------


def head_params():
    """取预训练模型的读出头权重（层归一化 + 线性投影），返回 numpy。"""
    import open_clip
    import torch
    from layerwise_drift import ensure_hf_endpoint

    ensure_hf_endpoint(verbose=False)
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device="cpu")
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    p = {
        "vis_ln_w": model.visual.ln_post.weight.detach().numpy().copy(),
        "vis_ln_b": model.visual.ln_post.bias.detach().numpy().copy(),
        "vis_proj": model.visual.proj.detach().numpy().copy(),
        "txt_ln_w": model.ln_final.weight.detach().numpy().copy(),
        "txt_ln_b": model.ln_final.bias.detach().numpy().copy(),
        "txt_proj": model.text_projection.detach().numpy().copy(),
    }
    return p, tokenizer, model


def _layernorm(X, w, b):
    """torch LayerNorm：对最后一维，**有偏**方差，eps=1e-5。"""
    mu = X.mean(axis=-1, keepdims=True)
    var = X.var(axis=-1, keepdims=True)
    return (X - mu) / np.sqrt(var + EPS_LN) * w + b


def project_vision(V, p):
    """(n, L, 768) → (n, L, 512)，过冻结的 ln_post + proj。"""
    Z = _layernorm(V.astype(np.float64), p["vis_ln_w"], p["vis_ln_b"])
    return Z @ p["vis_proj"]


def project_text(T, p):
    """(m, L, 512) → (m, L, 512)，过冻结的 ln_final + text_projection。"""
    Z = _layernorm(T.astype(np.float64), p["txt_ln_w"], p["txt_ln_b"])
    return Z @ p["txt_proj"]


def _l2(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12)


# --------------------------------------------------------------------------
# 概念锚点文本
# --------------------------------------------------------------------------


def class_texts(anchor_dir: str, template: str = "a photo of a {}"):
    """按 label 升序返回 200 条概念提示，以及 label→文本的映射。"""
    import cub_data

    name = cub_data.find_manifest(anchor_dir)
    with open(os.path.join(anchor_dir, f"{name}.json"), encoding="utf-8") as f:
        man = json.load(f)
    by_label = {}
    for it in man["items"]:
        by_label.setdefault(it["label"], it["class_name"])
    labels = sorted(by_label)
    texts = [template.format(by_label[l].lower()) for l in labels]
    return texts, labels, by_label


def concept_text_features(texts, p, tokenizer, model, cachedir=None):
    """用**冻结的**文本端编码概念词，返回各层原始特征 (m, L, 512)。"""
    import torch

    # 缓存键必须是**确定性**的：Python 的字符串 hash 每个进程都加盐随机化，
    # 用 hash() 会让"缓存"每次都落空（还会留下越来越多无用的缓存文件）。
    import hashlib

    key = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()[:12]
    path = os.path.join(cachedir or FEAT_DIR, f"concept_texts_{key}.npz")
    if os.path.exists(path):
        return np.load(path)["txt"]
    toks = tokenizer(texts)
    N = len(texts)
    n_lay = len(model.transformer.resblocks)
    store, hooks = {}, []
    for i, blk in enumerate(model.transformer.resblocks):
        hooks.append(blk.register_forward_hook(
            (lambda i: lambda m, inp, out: store.__setitem__(
                i, (out[0] if isinstance(out, tuple) else out).detach()))(i)))
    with torch.no_grad():
        _ = model.encode_text(toks)
    for h in hooks:
        h.remove()
    eot = toks.argmax(dim=-1)
    ar = torch.arange(N)
    out = []
    for l in range(n_lay):
        x = store[l]
        # open_clip 各版本/各塔的 block 布局不同：用 batch 大小判定，
        # 与 layerwise_drift.CLIPExtractor._seq_dim 同一套逻辑。
        if x.shape[0] == N and x.shape[1] != N:
            out.append(x[ar, eot].numpy())          # (N, L, D) batch-first
        else:
            out.append(x[eot, ar].numpy())          # (L, N, D) seq-first
    if cachedir:
        os.makedirs(cachedir, exist_ok=True)
        np.savez_compressed(path, txt=np.stack(out, axis=1))
    return np.stack(out, axis=1)


# --------------------------------------------------------------------------
# 概念剖面与漂移
# --------------------------------------------------------------------------


def concept_profile(Vt_raw, Tc_raw, p):
    """返回 (n, L, 200)：图像与概念锚点在各层的余弦相似度。"""
    Vh = _l2(project_vision(Vt_raw, p))          # (n, L, 512)
    Th = _l2(project_text(Tc_raw, p))            # (200, L, 512)
    L = Vh.shape[1]
    return np.stack([Vh[:, l, :] @ Th[:, l, :].T for l in range(L)], axis=1)


def zero_shot_acc(C, labels, n_classes):
    """概念剖面的零样本类准确率——该层概念读数是否有效的直接检查。"""
    L = C.shape[1]
    out = []
    for l in range(L):
        pred = C[:, l, :n_classes].argmax(axis=1)
        out.append(float(np.mean(pred == labels)))
    return np.array(out)


def concept_drift(C0, Ct, labels, n_classes, n_rep: int = 5,
                  seed: int = 0) -> dict:
    """四种逐概念漂移变体，返回 (L, n_classes) 矩阵。

    * ``colL1``  : 秩归一化后第 c 列的平均绝对变化（"响应的整体移动"）
    * ``within`` : 类 c 图像对概念 c 的平均相似度的下降
    * ``margin`` : (类内 − 类间) 特异性的下降
    * ``rank``   : 类 c 图像中，概念 c 为 argmax 的比例的下降（命中率变化）
    """
    L = C0.shape[1]
    rng = np.random.default_rng(seed)
    R0 = np.empty_like(C0)
    Rt = np.empty_like(Ct)
    for l in range(L):
        # 逐层对整张 (n, n_classes) 矩阵做秩归一化，保证跨检查点可比
        a = C0[:, l, :n_classes]
        b = Ct[:, l, :n_classes]
        r0 = a.argsort(axis=None).argsort().reshape(a.shape) / (a.size - 1.0)
        rt = b.argsort(axis=None).argsort().reshape(b.shape) / (b.size - 1.0)
        R0[:, l, :] = r0
        Rt[:, l, :] = rt

    out = {k: np.zeros((L, n_classes)) for k in ("colL1", "within", "margin", "rank")}
    for c in range(n_classes):
        idx = np.where(labels == c)[0]
        out["colL1"][:, c] = np.abs(R0[:, :, c] - Rt[:, :, c]).mean(axis=0)
        if len(idx) == 0:
            continue
        w0 = C0[idx, :, c].mean(axis=0)          # (L,)
        wt = Ct[idx, :, c].mean(axis=0)
        out["within"][:, c] = w0 - wt
        others = np.setdiff1d(np.arange(n_classes), [c])
        b0 = C0[np.ix_(idx, np.arange(L), others)].mean(axis=(0, 2))
        bt = Ct[np.ix_(idx, np.arange(L), others)].mean(axis=(0, 2))
        out["margin"][:, c] = (w0 - b0) - (wt - bt)
        hit0 = (C0[idx, :, :n_classes].argmax(axis=2) == c).mean(axis=0)
        hitt = (Ct[idx, :, :n_classes].argmax(axis=2) == c).mean(axis=0)
        out["rank"][:, c] = hit0 - hitt
    return out


def permutation_p(scores: np.ndarray, dirty: set[int], n_perm: int = 5000,
                  seed: int = 0) -> dict:
    """置换检验：打乱"哪些类是脏的"这个标签，得到 AUC 的零分布。

    为什么必须做：$n=200$ 类时 AUC 的标准误约 0.04，
    0.62 看着不小，但要用正确的零分布确认，而不是靠"大于 0.5"直觉。
    """
    rng = np.random.default_rng(seed)
    n = len(scores)
    k = len(dirty)
    y = np.array([1 if c in dirty else 0 for c in range(n)])
    auc_obs = auc_against(scores, dirty)["auc"]
    order = np.argsort(scores)                      # 升序名次
    ranks = (order.argsort() + 1).astype(float)
    R1 = ranks[y == 1].sum()
    n1, n2 = k, n - k
    U = R1 - n1 * (n1 + 1) / 2
    # 零分布用随机标签的 U 统计量（等价于随机 AUC）
    null = np.empty(n_perm)
    for i in range(n_perm):
        idx = rng.choice(n, size=n1, replace=False)
        m = np.zeros(n, bool)
        m[idx] = True
        null[i] = (ranks[m].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)
    p = float((null >= auc_obs).mean())
    mu, sd = float(null.mean()), float(null.std())
    z = (auc_obs - mu) / max(sd, 1e-12)
    return {"auc": auc_obs, "p_one_sided": p, "z": z,
            "null_mean": mu, "null_sd": sd}


def auc_against(scores: np.ndarray, dirty: set[int]) -> dict:
    y = np.array([1 if c in dirty else 0 for c in range(len(scores))])
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return {"auc": float("nan")}
    auc = float((pos[:, None] > neg[None, :]).mean()
                + 0.5 * (pos[:, None] == neg[None, :]).mean())
    order = np.argsort(-scores)
    best, bk = 0.0, 0
    for k in range(len(scores) + 1):
        pred = np.zeros(len(scores), int)
        pred[order[:k]] = 1
        acc = float((pred == y).mean())
        if acc > best:
            best, bk = acc, k
    return {"auc": auc, "best_acc": best, "best_k": bk,
            "dirty_mean": float(pos.mean()), "clean_mean": float(neg.mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-dir",
                    default=os.path.join(ROOT, "data", "anchor_cub5794"))
    ap.add_argument("--tag", default="het_big")
    ap.add_argument("--feat-dir", default=FEAT_DIR)
    ap.add_argument("--template", default="a photo of a {}")
    a = ap.parse_args()

    import cub_data
    from concept_drift import t0_anchor_features
    from exp_m1 import dirty_classes

    # ---- 标签与概念文本 ----
    texts, lab_list, by_label = class_texts(a.anchor_dir, a.template)
    C = len(texts)
    print(f"概念锚点 {C} 条，例：{texts[:2]} … {texts[-1]}")

    p, tokenizer, model = head_params()
    Tc = concept_text_features(texts, p, tokenizer, model, a.feat_dir)
    print(f"概念文本特征 {Tc.shape}")

    # ---- t0 与漂移后的图像原始特征 ----
    V0, T0, labels = t0_anchor_features(a.anchor_dir)
    zp = os.path.join(a.feat_dir, f"{a.tag}_anchor.npz")
    if not os.path.exists(zp):
        raise SystemExit(f"缺 {zp}")
    z = np.load(zp)
    Vt = z["vis"]
    if not np.array_equal(labels, z["labels"]):
        raise SystemExit("标签不一致")
    n_classes = int(labels.max()) + 1
    print(f"锚点 {V0.shape[0]}，层数 {V0.shape[1]}")

    C0 = concept_profile(V0, Tc, p)
    Ct = concept_profile(Vt, Tc, p)
    print(f"概念剖面 {C0.shape}（n × L × {C})")

    # ---- 有效性自检：概念剖面的零样本类准确率 ----
    a0 = zero_shot_acc(C0, labels, n_classes)
    at = zero_shot_acc(Ct, labels, n_classes)
    print(f"\n[D0] 概念剖面零样本类准确率（随机 = {1 / n_classes:.4f}）")
    print("     层  " + " ".join(f"{l:>7}" for l in range(len(a0))))
    print("     t0  " + " ".join(f"{v:>7.4f}" for v in a0))
    print("     末  " + " ".join(f"{v:>7.4f}" for v in at))

    # ---- 逐概念漂移与可辨识性 ----
    dr = concept_drift(C0, Ct, labels, n_classes)
    dirty = set(dirty_classes("HET", n_classes))
    print(f"\n[D1] 逐概念漂移四变体对污染类的可辨识性"
          f"（脏 {len(dirty)} vs 干净 {n_classes - len(dirty)}）")
    print(f"{'变体':<10}{'AUC(层均值)':>13}{'置换p':>9}{'z':>7}{'最佳acc':>10}"
          f"{'脏类均值':>12}{'干净均值':>12}")
    print("-" * 76)
    res = {}
    for k, M in dr.items():
        s = M.mean(axis=0)                    # 层均值——单一统计量，无层间多重性
        d = auc_against(s, dirty)
        pm = permutation_p(s, dirty)
        per_layer = [auc_against(M[l], dirty)["auc"] for l in range(M.shape[0])]
        res[k] = {"auc_mean_layer": d["auc"], "best_acc": d["best_acc"],
                  "dirty_mean": d["dirty_mean"], "clean_mean": d["clean_mean"],
                  "p_perm": pm["p_one_sided"], "z": pm["z"],
                  "per_layer_auc": per_layer,
                  "auc_best_layer": float(np.nanmax(per_layer)),
                  "best_layer": int(np.nanargmax(per_layer)),
                  "scores": s.tolist()}
        print(f"{k:<10}{d['auc']:>13.4f}{pm['p_one_sided']:>9.4f}{pm['z']:>7.2f}"
              f"{d['best_acc']:>10.4f}{d['dirty_mean']:>12.5f}"
              f"{d['clean_mean']:>12.5f}")
    print("-" * 76)

    best_k = max(res, key=lambda k: res[k]["auc_mean_layer"])
    b = res[best_k]
    n_var = len(res)
    p_bonf = min(1.0, b["p_perm"] * n_var)
    print(f"\n最好变体 = {best_k}（层均值 AUC {b['auc_mean_layer']:.4f}，"
          f"置换 p = {b['p_perm']:.4f}，Bonferroni×{n_var} 后 "
          f"p = {p_bonf:.4f}）")
    print(f"  逐层 AUC：" + " ".join(f"{v:.3f}" for v in b["per_layer_auc"]))
    print(f"  方向：脏类均值 {b['dirty_mean']:+.5f} vs 干净 {b['clean_mean']:+.5f}"
          f"（{'符合预期：污染使特异性下降' if b['dirty_mean'] > b['clean_mean'] else '**方向相反，需查**'}）")
    print(f"  参照：概念读出头有效的层只有末层（零样本准确率 "
          f"{a0[-1]:.3f} vs 其余 {a0[:-1].max():.3f}）")

    # 末层是**预先指定**的检验层（唯一概念读出头有效的层），
    # 因此单独做一次置换检验不涉及层间多重性。
    M = dr[best_k]
    last = M.shape[0] - 1
    pl = permutation_p(M[last], dirty)
    print(f"  末层（预先指定的有效层）单独检验：AUC = {pl['auc']:.4f}，"
          f"置换 p = {pl['p_one_sided']:.4f}，z = {pl['z']:.2f}")
    res[best_k]["last_layer_auc"] = pl["auc"]
    res[best_k]["last_layer_p"] = pl["p_one_sided"]

    if p_bonf < 0.05:
        print(f"⇒ **概念空间漂移能定位到概念**（AUC {b['auc_mean_layer']:.3f}，"
              f"校正后 p={p_bonf:.4f}）：创新点 4 的概念维**有信息可用**，")
        print(f"   但信号弱（AUC 约 0.6），λ 分配只能期望「略优于均匀」。")
    elif pl["p_one_sided"] < 0.05:
        print(f"⇒ **层均值不显著，但末层显著**（AUC {pl['auc']:.3f}，"
              f"p={pl['p_one_sided']:.4f}）。")
        print(f"   末层是预先指定的有效层（唯一概念读出头有效的层），"
              f"不涉及层间多重性。")
        print(f"   ⇒ 概念维**有弱信号，但只在末层**——"
              f"「层 × 概念」实际退化为「末层 × 概念」。")
    else:
        print(f"⇒ 概念空间漂移仍定位不到概念（层均值校正后 p={p_bonf:.3f}，"
              f"末层 p={pl['p_one_sided']:.3f}）。")
        print(f"   应据此下调创新点 4：保留层维度，概念维列为未来工作。")

    out = {"anchor_dir": a.anchor_dir, "tag": a.tag, "n_classes": n_classes,
           "template": a.template, "zero_shot_acc_t0": a0.tolist(),
           "zero_shot_acc_end": at.tolist(),
           "variants": res, "n_dirty": len(dirty)}
    q = os.path.join(RESULT_DIR, f"concept_space_{a.tag}.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")
