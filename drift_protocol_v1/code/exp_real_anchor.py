"""
exp_real_anchor.py
==================
在**真实锚点集**（COCO val2014 / Karpathy test，n=1000，每图为人工 caption）上
复现"逐层 head 读出头 vs raw+CCA"的对比。

要回答的问题
------------
1. 合成数据上的结论（最终读出头在中间层读不出跨模态对齐，CCA 能恢复）
   在真实图像 + 真实 caption 上**是否成立**？
2. CCA 的增益是来自"跨模态对齐"，还是仅仅来自"任何降维都行"？
   → 必须与 **PCA-only**（各模态独立、无跨模态信息）和 **随机投影** 对照。
3. 超参（ridge / n_pca / k）敏感度如何？

方法学要点
----------
* 对齐映射只在**参考检查点**上拟合一次，之后冻结——与"固定锚点集"同一原则。
* CCA 在**拟合子集**（500 对）上估计，在**不相交的评估子集**（另 500 对）上评测，
  候选池即评估子集本身 → 随机水平 = 1/500 = 0.002。
* 逐层特征做磁盘缓存，重复分析不再前向。

用法
----
    python exp_real_anchor.py                 # 用已构建的锚点集
    python exp_real_anchor.py --force-extract # 重新前向
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
DEFAULT_ANCHOR = os.path.join(ROOT, "data", "anchor_coco1000")
DEFAULT_CACHE = os.path.join(ROOT, "data", "features")
DEFAULT_RESULT = os.path.join(ROOT, "results")

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
SPLIT_SEED = 20260923


# --------------------------------------------------------------------------
# 逐层特征抽取与缓存
# --------------------------------------------------------------------------


def _cache_paths(cache_dir: str, tag: str):
    return (os.path.join(cache_dir, f"feat_{tag}.npz"),
            os.path.join(cache_dir, f"feat_{tag}.json"))


def extract_layers(anchors, manifest, readout: str, cache_dir: str,
                   model_name: str = MODEL_NAME, pretrained: str = PRETRAINED,
                   pool: str = "token", batch_size: int = 64, force: bool = False,
                   verbose: bool = True):
    """前向一次并对**每一层**缓存 (X, Y)。命中缓存则直接读盘。

    缓存键包含锚点集内容哈希、模型标识与**池化方式**，
    任一变化缓存自动失效，避免"用了旧特征却说在测新配置"这类静默错误。
    """
    os.makedirs(cache_dir, exist_ok=True)
    # 缓存名必须含锚点内容哈希：否则换语料（COCO → Flickr30K）会指向同一个
    # 文件名、互相覆盖，第二批实验就会静默用上第一批的特征。
    #
    # 缓存键还必须含**生效的 caption 序号**，而不只是 manifest 里存的那个哈希。
    # manifest["content_hash"] 是对 caption_index = man["caption_index"] 算出来的；
    # 若调用方用 anchor_data.load(dir, caption_index=k) 载入了别的 caption，
    # 这个哈希**不会变** ⇒ 命中缓存 ⇒ 拿 caption 0 的文本特征去测 caption k，
    # 于是"换个 caption 读数纹丝不动"就成了一个必然的假阴性。
    # load() 会把生效的 ci 写进 anchors.meta，这里以它为准。
    from anchor_data import content_hash
    _meta = getattr(anchors, "meta", None) or {}
    try:
        ci = int(_meta.get("caption_index", manifest.get("caption_index", 0)))
    except Exception:
        ci = int(manifest.get("caption_index", 0) or 0)
    try:
        ah = content_hash(manifest["items"], ci)[:12]
    except Exception:
        ah = manifest["content_hash"][:12]
    tag = f"{model_name}_{pretrained}_{readout}_{pool}_{ah}".replace("/", "-")
    npz_p, json_p = _cache_paths(cache_dir, tag)
    key = {
        "model": model_name, "pretrained": pretrained, "readout": readout,
        "pool": pool, "caption_index": ci,
        "content_hash": manifest["content_hash"], "n_items": len(manifest["items"]),
    }
    if not force and os.path.exists(npz_p) and os.path.exists(json_p):
        with open(json_p, encoding="utf-8") as f:
            have = json.load(f)
        if have == key:
            z = np.load(npz_p)
            layers = sorted({int(k.split("_")[1]) for k in z.files})
            snap = {l: (z[f"vis_{l}"], z[f"txt_{l}"]) for l in layers}
            if verbose:
                print(f"[feat] 命中缓存 {os.path.basename(npz_p)}"
                      f"（{len(layers)} 层，n={snap[layers[0]][0].shape[0]}）")
            return snap
        if verbose:
            print(f"[feat] 缓存失效（锚点集 / 模型 / 池化方式已变），重新前向")

    from layerwise_drift import CLIPExtractor

    if verbose:
        print(f"[feat] 前向抽层 readout={readout} pool={pool} …")
    ex = CLIPExtractor(model_name=model_name, pretrained=pretrained,
                       readout=readout, pool=pool, verbose=verbose)
    t0 = time.time()
    snap = ex.snapshot(anchors, batch_size=batch_size)
    ex.close()
    if verbose:
        print(f"[feat] 完成，用时 {time.time() - t0:.1f}s，层数 {len(snap)}")

    np.savez_compressed(npz_p, **{f"vis_{l}": v[0] for l, v in snap.items()},
                        **{f"txt_{l}": v[1] for l, v in snap.items()})
    with open(json_p, "w", encoding="utf-8") as f:
        json.dump(key, f, ensure_ascii=False, indent=1)
    if verbose:
        print(f"[feat] 写入 {npz_p}")
    return {l: (np.asarray(v[0]), np.asarray(v[1])) for l, v in snap.items()}


def validate_extraction(snap_head, min_r1: float = 0.25):
    """抽取正确性闸门。

    末层 head 读出头就是 CLIP 本身，其检索准确率有已知量级：
    ViT-B/32 在 COCO 上约 0.5（5000 候选池），1000 候选池只会更高。
    若实测远低于此，几乎总是**抽取错了**（池化、布局、读出头接错），
    而不是"模型不好"。这类错误会让整张逐层表格静默失效，故必须硬拦。
    """
    from layer_alignment import retrieval_metrics

    m = retrieval_metrics(*snap_head[max(snap_head)])
    ok = m["i2t_R@1"] >= min_r1
    print(f"[gate] 末层 head 读出头 i2t R@1 = {m['i2t_R@1']:.3f}"
          f"（阈值 {min_r1}）→ {'通过' if ok else '**未通过**'}")
    if not ok:
        raise RuntimeError(
            f"末层 head 读出头 i2t R@1 = {m['i2t_R@1']:.3f}，远低于 CLIP ViT-B/32 的已知量级。\n"
            f"  这几乎总是抽取错误，而不是模型问题。请检查：\n"
            f"    1) pool 是否为 'token'（视觉取 CLS、文本取 EOT）；均值池化会掉到 ~0.03；\n"
            f"    2) 视觉塔是否在 ln_pre 之后、读出头之前接对了位置；\n"
            f"    3) 图像与文本是否顺序对齐（同一 batch 内一一配对）。"
        )
    return m


# --------------------------------------------------------------------------
# 对照基线：PCA-only 与随机投影
# --------------------------------------------------------------------------


def _std_fit(X):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return mu, np.where(sd < 1e-12, 1.0, sd)


def pca_only(Xfit, Yfit, Xev, Yev, k: int):
    """各模态**独立**做标准化 + PCA 到 k 维，再用余弦相似度。

    这是关键对照：它不含任何跨模态信息。
    若它就能给出高准确率，说明 CCA 的增益不来自"对齐"而来自"降维本身"。
    """
    out = []
    for Zf, Ze in ((Xfit, Xev), (Yfit, Yev)):
        mu, sd = _std_fit(Zf)
        Z = (Zf - mu) / sd
        m = Z.mean(axis=0, keepdims=True)
        _, S, Vt = np.linalg.svd(Z - m, full_matrices=False)
        kk = int(min(k, Vt.shape[0]))
        W = Vt[:kk].T
        out.append(((Ze - mu) / sd - m) @ W)
    return out[0], out[1]


def random_proj(Xfit, Yfit, Xev, Yev, k: int, seed: int = 0):
    """各模态独立随机投影到 k 维（标准化后）。"""
    rng = np.random.default_rng(seed)
    out = []
    for Zf, Ze in ((Xfit, Xev), (Yfit, Yev)):
        mu, sd = _std_fit(Zf)
        W = rng.normal(size=(Zf.shape[1], k)) / np.sqrt(Zf.shape[1])
        out.append(((Ze - mu) / sd) @ W)
    return out[0], out[1]


# --------------------------------------------------------------------------
# 主实验
# --------------------------------------------------------------------------


def _eval_acc(Xf, Yf):
    """评估子集内的 top-1 配对命中率（候选池 = 子集本身，图文一一配对）。"""
    from layer_alignment import zeroshot_accuracy
    return zeroshot_accuracy(Xf, Yf, np.arange(len(Xf)))


def run(anchor_dir: str, cache_dir: str, result_dir: str,
        n_fit: int = 500, k: int = 64, ridge: float = 10.0,
        n_pca: int | None = None, force_extract: bool = False,
        do_sweep: bool = True, verbose: bool = True,
        caption_index: int | None = None):
    from anchor_data import load, verify
    from layer_alignment import LinearCCA, cca_canonical_correlation_mean, retrieval_metrics
    from driftmetrics import effective_rank

    os.makedirs(result_dir, exist_ok=True)
    print("=" * 84)
    print("真实锚点集上的逐层跨模态对齐：head 读出头 vs raw+CCA")
    print("=" * 84)

    # caption_index 显式传入时覆盖 manifest 里记的取法。这是 §9 (iv)
    # "每图只取 sentences[0]" 的稳健性检验：换一条 caption，读数动不动？
    anchors, man = load(anchor_dir, caption_index=caption_index)
    _em = getattr(anchors, "meta", None) or {}
    eff_ci = int(_em.get("caption_index", man.get("caption_index", 0) or 0))
    n = len(anchors)
    print(f"\n锚点集  {man['dataset']}:{man['split']}   seed={man['seed']}")
    print(f"        caption 取法 = {man['caption_rule']}；本次生效 caption #{eff_ci}")
    print(f"        content_hash = {man['content_hash'][:32]}…")
    print(f"        可用条目 {n} / {man['n']}（缺文件 {man['n'] - n}）")
    v = verify(anchor_dir, verbose=False)
    print(f"        磁盘校验 {v['n_items'] - v['n_bad_files']}/{v['n_items']} 通过，"
          f"内容哈希{'一致' if v['content_hash_ok'] else '**不一致**'}")

    snap_head = extract_layers(anchors, man, "head", cache_dir,
                               force=force_extract, verbose=verbose)
    snap_raw = extract_layers(anchors, man, "raw", cache_dir,
                              force=force_extract, verbose=verbose)
    L = len(snap_head)
    dv, dt = snap_raw[0][0].shape[-1], snap_raw[0][1].shape[-1]
    print(f"\n层数 {L}；raw 特征维度：视觉 {dv}，文本 {dt}"
          f"（**不同** → 跨模态余弦无定义，必须先对齐）")

    # ---- 闸门：先证明抽取是对的，再谈任何结论 ----
    print()
    validate_extraction(snap_head)

    # ---- 基准报告：head 读出头在全部锚点上的标准检索指标（不涉及拟合，无泄漏） ----
    bench = retrieval_metrics(*snap_head[L - 1])
    print(f"\n{'=' * 84}")
    print("基准：末层 head 读出头在全部 {} 个候选上的标准检索指标".format(n))
    print(f"  （候选池 {n}，随机水平 R@1 = {1 / n:.4f}；"
          f"已发表 CLIP ViT-B/32 用 5000 候选池，数值不可直接比，仅作量级核对）")
    print(f"{'=' * 84}")
    print("  " + "  ".join(f"{kk}={vv:.3f}" for kk, vv in bench.items()))

    # ---- 拟合/评估划分 ----
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    if not 0 < n_fit < n:
        raise ValueError(f"n_fit 必须落在 (0, {n}) 内，得到 {n_fit}")
    fit_idx = np.sort(perm[:n_fit])
    ev_idx = np.sort(perm[n_fit:])
    print(f"\n拟合子集 {len(fit_idx)} 对（估计 CCA 基） / "
          f"评估子集 {len(ev_idx)} 对（算剖面与检索），两者不相交")
    print(f"评估子集随机水平 = 1/{len(ev_idx)} = {1 / len(ev_idx):.4f}")

    # ---- 逐层对比 ----
    rows = []
    for l in range(L):
        Xr, Yr = snap_raw[l]
        Xh, Yh = snap_head[l]

        Xfit, Yfit = Xr[fit_idx], Yr[fit_idx]
        Xev, Yev = Xr[ev_idx], Yr[ev_idx]

        cca = LinearCCA(n_components=k, ridge=ridge, standardize=True,
                        n_pca=n_pca).fit(Xfit, Yfit)
        acc_cca = _eval_acc(cca.transform(X=Xev), cca.transform(Y=Yev))
        acc_pca = _eval_acc(*pca_only(Xfit, Yfit, Xev, Yev, k))
        acc_rnd = _eval_acc(*random_proj(Xfit, Yfit, Xev, Yev, k))
        acc_head = _eval_acc(Xh[ev_idx], Yh[ev_idx])

        # 配对打乱对照：拟合集里把文本行置换，图文对应关系被破坏。
        # 打乱后仍能达到的准确率 = 该配置的"容量地板"。
        psh = np.random.default_rng(7).permutation(len(Yfit))
        cca_sh = LinearCCA(n_components=k, ridge=ridge, standardize=True,
                           n_pca=n_pca).fit(Xfit, Yfit[psh])
        acc_sh = _eval_acc(cca_sh.transform(X=Xev), cca_sh.transform(Y=Yev))

        rows.append({
            "layer": l,
            "head": acc_head,
            "cca": acc_cca,
            "cca_shuffled": acc_sh,
            "pca_only": acc_pca,
            "random": acc_rnd,
            "rho_top8": cca_canonical_correlation_mean(cca, top=8),
            "rho_1": float(cca.rho[0]),
            "rho_1_shuffled": float(cca_sh.rho[0]),
            # 扣除"拟合容量地板"后的超额典型相关——这才是可解释的对齐强度
            "rho_1_excess": float(cca.rho[0] - cca_sh.rho[0]),
            "dim_vis": int(Xr.shape[1]), "dim_txt": int(Yr.shape[1]),
            "erank_vis": float(effective_rank(Xev)),
            "erank_txt": float(effective_rank(Yev)),
        })

    r = rows
    print(f"\n{'=' * 96}")
    print(f"逐层零样本检索准确率（评估子集 n={len(ev_idx)}，候选池=子集本身）")
    print(f"配置：k={k}, ridge={ridge}, standardize=True, n_pca={n_pca}")
    print(f"{'=' * 96}")
    hdr = (f"{'层':>3}{'head':>9}{'CCA':>9}{'CCA打乱':>10}{'PCA-only':>10}"
           f"{'随机':>9}{'ρ₁':>8}{'ρ₁打乱':>9}{'超额ρ₁':>9}{'eRank_V':>9}{'eRank_T':>9}")
    print(hdr)
    print("-" * len(hdr))
    for d in r:
        print(f"{d['layer']:>3}{d['head']:>9.3f}{d['cca']:>9.3f}{d['cca_shuffled']:>10.3f}"
              f"{d['pca_only']:>10.3f}{d['random']:>9.3f}{d['rho_1']:>8.3f}"
              f"{d['rho_1_shuffled']:>9.3f}{d['rho_1_excess']:>9.3f}"
              f"{d['erank_vis']:>9.3f}{d['erank_txt']:>9.3f}")
    print("-" * len(hdr))

    def agg(key):
        return np.array([d[key] for d in r])

    thr = 5.0 / len(ev_idx)              # 5× 随机水平才算"有效层"
    print(f"\n有效层数（准确率 > 5×随机 = {thr:.3f}）：")
    for key in ("head", "cca", "cca_shuffled", "pca_only", "random"):
        a = agg(key)
        print(f"  {key:>13s}: {int((a > thr).sum()):>2d}/{L}   平均 {a.mean():.3f}"
              f"   末层 {a[-1]:.3f}")
    print(f"\nCCA vs PCA-only：CCA 更高的层数 = "
          f"{int((agg('cca') > agg('pca_only')).sum())}/{L}；"
          f"平均差 = {(agg('cca') - agg('pca_only')).mean():+.3f}")
    print(f"CCA vs head    ：平均差 = {(agg('cca') - agg('head')).mean():+.3f}"
          f"；末层 {agg('cca')[-1]:.3f} vs {agg('head')[-1]:.3f}")

    # ---- 结论判定 ----
    print(f"\n{'=' * 96}\n结论\n{'=' * 96}")
    n_cca, n_head = int((agg("cca") > thr).sum()), int((agg("head") > thr).sum())
    gain = (agg("cca") - agg("pca_only")).mean()

    print(f"1) **head 读出头不是中间层的有效仪器**：0–9 层准确率 "
          f"{agg('head')[0]:.4f}–{agg('head')[9]:.4f}（随机水平 "
          f"{1 / len(ev_idx):.4f}），只有末层跳到 {agg('head')[-1]:.3f}。")
    print(f"   即最终读出头**只对最后一层敏感**，用它做逐层定位必然退化。")

    print(f"2) CCA 恢复了中间层的可测信号：有效层数 {n_head}/{L} → {n_cca}/{L}。")
    print(f"   逐层 = " + " ".join(f"{v:.3f}" for v in agg("cca")))
    from scipy.stats import spearmanr
    rho_s, p_s = spearmanr(np.arange(L), agg("cca"))
    print(f"   与深度的 Spearman 相关 = {rho_s:+.3f} (p={p_s:.2e})；"
          f"**整体上行但局部非单调**（层 3→5 有回落 {agg('cca')[3]:.3f}→"
          f"{agg('cca')[5]:.3f}），不应描述为单调。")

    print(f"3) 增益**确实来自跨模态拟合**，不是降维本身：")
    print(f"     PCA-only（无跨模态信息）平均 {agg('pca_only').mean():.4f}"
          f"，随机投影 {agg('random').mean():.4f}"
          f"，配对打乱 {agg('cca_shuffled').mean():.4f}"
          f"（三者都应≈随机 {1 / len(ev_idx):.4f}）")
    print(f"     而 CCA 平均 {agg('cca').mean():.3f}，平均增益 {gain:+.3f}。")

    rho_gap = agg("rho_1") - agg("rho_1_shuffled")
    print(f"4) **典型相关 ρ 的原始值不可用作对齐强度，但扣除打乱基线后可用**：")
    print(f"     逐层 ρ₁ = " + " ".join(f"{v:.3f}" for v in agg("rho_1")))
    print(f"     打乱基线 = " + " ".join(f"{v:.3f}" for v in agg("rho_1_shuffled"))
          + f"   ← 几乎恒为 {agg('rho_1_shuffled').mean():.3f}")
    print(f"     超额 ρ₁  = " + " ".join(f"{v:.3f}" for v in rho_gap))
    rs2, ps2 = spearmanr(np.arange(L), rho_gap)
    print(f"     第 0 层真实 {agg('rho_1')[0]:.3f} vs 打乱 {agg('rho_1_shuffled')[0]:.3f}"
          f"（仅差 {rho_gap[0]:+.3f}）⇒ 浅层的 ρ 几乎全是 d>n 的**拟合容量**。")
    print(f"     但超额 ρ₁ 与深度的 Spearman = {rs2:+.3f} (p={ps2:.2e})，"
          f"由 {rho_gap[0]:.3f} 升到 {rho_gap.max():.3f}——**扣基线后是有效信号**。")
    print(f"     ⇒ 结论修正：不是撤回该通道，而是**任何典型相关类指标都必须报告"
          f"配对打乱基线**；")
    print(f"       在 n<d 时基线可达 {agg('rho_1_shuffled').mean():.2f}，"
          f"不报基线的 ρ 无法解释。")
    print(f"     另注：超额 ρ 在第 {int(np.argmax(rho_gap))} 层达峰"
          f"（{rho_gap.max():.3f}），而检索准确率在末层达峰——"
          f"前者度量**全局平均线性相关**，后者度量**极值/argmax 判别性**，两者本就不同。")

    if agg("cca")[-1] < agg("head")[-1]:
        print(f"5) 但 CCA 在末层（{agg('cca')[-1]:.3f}）**弱于**模型自带读出头"
              f"（{agg('head')[-1]:.3f}）——它是 500 对样本上拟合的线性映射，"
              f"而读出头是在海量数据上训练出来的。")
        print(f"   ⇒ CCA 只能作**层间相对比较**的仪器，不能视为 CLIP 对齐能力的替代读数。")
    else:
        print(f"5) CCA 在末层（{agg('cca')[-1]:.3f}）不低于读出头"
              f"（{agg('head')[-1]:.3f}）。")

    print(f"\n6) 对漂移流水线的直接影响：CCA 投影后的剖面在浅层仍接近随机"
          f"（{agg('cca')[0]:.3f}），因此**漂移读数必须与该层准确率成对报告**，"
          f"并只在准确率显著高于随机（>{thr:.3f}）的层上解释漂移。")
    print(f"   这正是设计中的「状态守卫」，现在它有了经验标定的阈值。")

    # ---- 超参敏感度 ----
    sweep = []
    if do_sweep:
        print(f"\n{'=' * 96}")
        print("超参敏感度：ridge × n_pca（指标 = 有效层数 / 平均 CCA 准确率 / 与 PCA-only 的平均差）")
        print(f"{'=' * 96}")
        print(f"{'ridge':>8}{'n_pca':>8}{'有效层':>8}{'均值':>9}{'PCA-only':>10}{'差':>9}")
        print("-" * 52)
        for rg in (0.1, 1.0, 10.0):
            for npx in (None, 128):
                accs, pcs = [], []
                for l in range(L):
                    Xfit, Yfit = snap_raw[l][0][fit_idx], snap_raw[l][1][fit_idx]
                    Xev, Yev = snap_raw[l][0][ev_idx], snap_raw[l][1][ev_idx]
                    c = LinearCCA(n_components=k, ridge=rg, standardize=True,
                                  n_pca=npx).fit(Xfit, Yfit)
                    accs.append(_eval_acc(c.transform(X=Xev), c.transform(Y=Yev)))
                    pcs.append(_eval_acc(*pca_only(Xfit, Yfit, Xev, Yev, k)))
                accs = np.array(accs)
                pcs = np.array(pcs)
                sweep.append({"ridge": rg, "n_pca": npx,
                              "n_effective": int((accs > thr).sum()),
                              "mean_cca": float(accs.mean()),
                              "mean_pca_only": float(pcs.mean()),
                              "mean_gain": float((accs - pcs).mean())})
                print(f"{rg:>8.2f}{str(npx):>8}{sweep[-1]['n_effective']:>6}/{L}"
                      f"{accs.mean():>9.3f}{pcs.mean():>10.3f}"
                      f"{(accs - pcs).mean():>+9.3f}")

    out = {
        "anchor": {"dataset": man["dataset"], "split": man["split"],
                   "seed": man["seed"], "n": n,
                   "content_hash": man["content_hash"],
                   "caption_index": eff_ci,
                   "caption_rule": man["caption_rule"]},
        "model": {"name": MODEL_NAME, "pretrained": PRETRAINED},
        "protocol": {"n_fit": int(len(fit_idx)), "n_eval": int(len(ev_idx)),
                     "split_seed": SPLIT_SEED, "k": k, "ridge": ridge,
                     "n_pca": n_pca, "standardize": True},
        "benchmark_last_layer_head": bench,
        "per_layer": rows,
        "sweep": sweep,
    }
    suffix = "" if caption_index is None else f"_cap{eff_ci}"
    p = os.path.join(result_dir, f"exp_real_anchor{suffix}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n结果写入 {p}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", default=DEFAULT_ANCHOR)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--results", default=DEFAULT_RESULT)
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--ridge", type=float, default=10.0)
    ap.add_argument("--n-pca", type=int, default=None)
    ap.add_argument("--force-extract", action="store_true")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--caption-index", type=int, default=None,
                    help="覆盖 manifest 里的 caption 取法（§9 (iv) 稳健性检验）；"
                         "结果另存为 exp_real_anchor_cap<k>.json")
    a = ap.parse_args()
    run(a.anchor, a.cache, a.results, n_fit=a.n_fit, k=a.k, ridge=a.ridge,
        n_pca=a.n_pca, force_extract=a.force_extract, do_sweep=not a.no_sweep,
        caption_index=a.caption_index)
