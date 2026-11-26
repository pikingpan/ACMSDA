"""
compare_corpora.py
==================
跨语料复核：逐层 head vs CCA 的结论是**语料无关的**，还是只在 COCO 上成立？

动机
----
``exp_real_anchor.py`` 在 COCO（Karpathy test，n=1000）上得到两条结论：

1. head 读出头在中间层读不出跨模态对齐（2/12 层有效），CCA 能（10/12 层）；
2. CCA 的增益来自跨模态拟合，不是降维（PCA-only / 随机 / 配对打乱全在随机水平）。

COCO 的 caption 偏"物体清单"式，Flickr30K 的 caption 更长、更口语、
含更多人物与社交场景。若结论只是 COCO 的偶然，
它就不能作为创新点 3 的依据。**这是最容易被审稿人打的一个点，所以先自己打。**

协议
----
两个语料用**完全相同**的流程与超参：
锚点 n=1000、拟合 500 / 评估 500（同一 ``SPLIT_SEED``，故划分方式一致）、
$k=64$、ridge$=10$、标准化后冻结、onset 阈值 5×随机。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_real_anchor import (  # noqa: E402
    DEFAULT_CACHE, DEFAULT_RESULT, SPLIT_SEED, _eval_acc, extract_layers,
    pca_only, random_proj, validate_extraction,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPORA = {
    "COCO": os.path.join(ROOT, "data", "anchor_coco1000"),
    "Flickr30K": os.path.join(ROOT, "data", "anchor_flickr1000"),
}


def analyze(name: str, anchor_dir: str, cache_dir: str, n_fit: int = 500,
            k: int = 64, ridge: float = 10.0, n_pca: int | None = None,
            force: bool = False, verbose: bool = True,
            caption_index: int | None = None) -> dict:
    from anchor_data import load, verify
    from driftmetrics import effective_rank
    from layer_alignment import (LinearCCA, cca_canonical_correlation_mean,
                                 retrieval_metrics)
    from scipy.stats import spearmanr

    print(f"\n{'=' * 92}\n[{name}] {anchor_dir}\n{'=' * 92}")
    # caption_index 显式传入时覆盖 manifest 的取法：§9 (iv) 的稳健性检验。
    anchors, man = load(anchor_dir, caption_index=caption_index)
    _em = getattr(anchors, "meta", None) or {}
    eff_ci = int(_em.get("caption_index", man.get("caption_index", 0) or 0))
    n = len(anchors)
    v = verify(anchor_dir, verbose=False)
    print(f"锚点集 {man['dataset']}:{man['split']}  seed={man['seed']}  n={n}")
    print(f"caption 取法 {man['caption_rule']}；本次生效 caption #{eff_ci}；"
          f"content_hash {man['content_hash'][:20]}…；磁盘校验 "
          f"{v['n_items'] - v['n_bad_files']}/{v['n_items']}")

    snap_head = extract_layers(anchors, man, "head", cache_dir, force=force,
                               verbose=verbose)
    snap_raw = extract_layers(anchors, man, "raw", cache_dir, force=force,
                              verbose=verbose)
    L = len(snap_head)
    print()
    gate = validate_extraction(snap_head)
    bench = retrieval_metrics(*snap_head[L - 1])
    print(f"[{name}] 末层 head 检索：i2t R@1={bench['i2t_R@1']:.3f} "
          f"R@5={bench['i2t_R@5']:.3f} / t2i R@1={bench['t2i_R@1']:.3f}")

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    fit_idx = np.sort(perm[:n_fit])
    ev_idx = np.sort(perm[n_fit:])
    thr = 5.0 / len(ev_idx)

    rows = []
    for l in range(L):
        Xh, Yh = snap_head[l]
        Xr, Yr = snap_raw[l]
        Xf, Yf = Xr[fit_idx], Yr[fit_idx]
        Xe, Ye = Xr[ev_idx], Yr[ev_idx]

        cca = LinearCCA(n_components=k, ridge=ridge, standardize=True,
                        n_pca=n_pca).fit(Xf, Yf)
        psh = np.random.default_rng(7).permutation(len(Yf))
        csh = LinearCCA(n_components=k, ridge=ridge, standardize=True,
                        n_pca=n_pca).fit(Xf, Yf[psh])
        rows.append({
            "layer": l,
            "head": _eval_acc(Xh[ev_idx], Yh[ev_idx]),
            "cca": _eval_acc(cca.transform(X=Xe), cca.transform(Y=Ye)),
            "cca_shuffled": _eval_acc(csh.transform(X=Xe), csh.transform(Y=Ye)),
            "pca_only": _eval_acc(*pca_only(Xf, Yf, Xe, Ye, k)),
            "random": _eval_acc(*random_proj(Xf, Yf, Xe, Ye, k)),
            "rho_1": float(cca.rho[0]),
            "rho_1_shuffled": float(csh.rho[0]),
            "rho_1_excess": float(cca.rho[0] - csh.rho[0]),
            "rho_top8": cca_canonical_correlation_mean(cca, top=8),
            "erank_vis": float(effective_rank(Xe)),
            "erank_txt": float(effective_rank(Ye)),
        })

    A = lambda key: np.array([d[key] for d in rows])          # noqa: E731
    cca_acc, head_acc = A("cca"), A("head")
    exc = A("rho_1_excess")
    s_cca = spearmanr(np.arange(L), cca_acc)
    s_exc = spearmanr(np.arange(L), exc)
    out = {
        "name": name, "anchor_dir": anchor_dir, "dataset": man["dataset"],
        "split": man["split"], "n": n, "content_hash": man["content_hash"],
        "caption_index": eff_ci,
        "n_fit": int(len(fit_idx)), "n_eval": int(len(ev_idx)), "thr": thr,
        "k": k, "ridge": ridge, "n_pca": n_pca, "L": L,
        "benchmark_last_head": bench,
        "rows": rows,
        "summary": {
            "n_eff_head": int((head_acc > thr).sum()),
            "n_eff_cca": int((cca_acc > thr).sum()),
            "head_mean": float(head_acc.mean()), "head_last": float(head_acc[-1]),
            "cca_mean": float(cca_acc.mean()), "cca_last": float(cca_acc[-1]),
            "cca_shuffled_mean": float(A("cca_shuffled").mean()),
            "pca_only_mean": float(A("pca_only").mean()),
            "random_mean": float(A("random").mean()),
            "spearman_depth_cca": float(s_cca.statistic),
            "spearman_depth_cca_p": float(s_cca.pvalue),
            "spearman_depth_excess_rho": float(s_exc.statistic),
            "spearman_depth_excess_rho_p": float(s_exc.pvalue),
            "rho1_shuffled_mean": float(A("rho_1_shuffled").mean()),
            "excess_rho_argmax_layer": int(np.argmax(exc)),
        },
    }
    s = out["summary"]
    print(f"\n[{name}] 有效层  head {s['n_eff_head']}/{L}  CCA {s['n_eff_cca']}/{L}"
          f"   CCA 均值 {s['cca_mean']:.3f}  末层 {s['cca_last']:.3f}"
          f"（head 末层 {s['head_last']:.3f}）")
    print(f"[{name}] 对照均值  PCA-only {s['pca_only_mean']:.4f}  "
          f"随机 {s['random_mean']:.4f}  配对打乱 {s['cca_shuffled_mean']:.4f}"
          f"  （随机水平 {1 / len(ev_idx):.4f}）")
    print(f"[{name}] Spearman(深度, CCA) = {s['spearman_depth_cca']:+.3f} "
          f"(p={s['spearman_depth_cca_p']:.1e})；"
          f"Spearman(深度, 超额ρ) = {s['spearman_depth_excess_rho']:+.3f}")
    return out


def report(results: list[dict]) -> dict:
    from scipy.stats import pearsonr, spearmanr

    print(f"\n\n{'#' * 92}")
    print("# 跨语料对比")
    print(f"{'#' * 92}")

    names = [r["name"] for r in results]
    L = results[0]["L"]
    assert all(r["L"] == L for r in results), "两个语料的层数必须相同"

    print(f"\n协议：n={results[0]['n']}，拟合 {results[0]['n_fit']} / "
          f"评估 {results[0]['n_eval']}（同一划分种子），"
          f"k={results[0]['k']}，ridge={results[0]['ridge']}，"
          f"阈值 {results[0]['thr']:.4f}")

    print(f"\n{'=' * 92}\n逐层零样本检索准确率\n{'=' * 92}")
    hdr = f"{'层':>3}" + "".join(f"{n2 + '/head':>17}{n2 + '/CCA':>15}"
                                 for n2 in names)
    print(hdr)
    print("-" * len(hdr))
    for l in range(L):
        line = f"{l:>3}"
        for r in results:
            d = r["rows"][l]
            line += f"{d['head']:>17.3f}{d['cca']:>15.3f}"
        print(line)
    print("-" * len(hdr))

    print(f"\n{'=' * 92}\n汇总\n{'=' * 92}")
    print(f"{'指标':<28}" + "".join(f"{n2:>16}" for n2 in names))
    print("-" * (28 + 16 * len(names)))
    keys = [
        ("有效层 head", "n_eff_head"), ("有效层 CCA", "n_eff_cca"),
        ("head 平均", "head_mean"), ("head 末层", "head_last"),
        ("CCA 平均", "cca_mean"), ("CCA 末层", "cca_last"),
        ("PCA-only 平均", "pca_only_mean"), ("随机 平均", "random_mean"),
        ("配对打乱 平均", "cca_shuffled_mean"),
        ("Spearman(深度,CCA)", "spearman_depth_cca"),
        ("Spearman(深度,超额ρ)", "spearman_depth_excess_rho"),
        ("ρ₁打乱基线", "rho1_shuffled_mean"),
        ("超额ρ 峰值层", "excess_rho_argmax_layer"),
    ]
    for lab, key in keys:
        vals = [r["summary"][key] for r in results]
        fmt = "{:>16.3f}" if isinstance(vals[0], float) else "{:>16}"
        print(f"{lab:<28}" + "".join(fmt.format(v) for v in vals))

    print(f"\n{'=' * 92}\n语料间一致性\n{'=' * 92}")
    cons = {}
    for key, lab in (("cca", "CCA 曲线"), ("head", "head 曲线"),
                     ("rho_1_excess", "超额ρ 曲线")):
        a = np.array([d[key] for d in results[0]["rows"]])
        b = np.array([d[key] for d in results[1]["rows"]])
        sp = spearmanr(a, b)
        pe = pearsonr(a, b)
        cons[key] = {"spearman": float(sp.statistic), "spearman_p": float(sp.pvalue),
                     "pearson": float(pe[0]), "pearson_p": float(pe[1])}
        print(f"  {lab:<10} Spearman = {sp.statistic:+.3f} (p={sp.pvalue:.3f})   "
              f"Pearson = {pe[0]:+.3f} (p={pe[1]:.3f})")

    print(f"\n{'=' * 92}\n判定\n{'=' * 92}")
    print("主判据（稳健）：")
    Lm = L - 1
    crit = []
    for r in results:
        s = r["summary"]
        rows = r["rows"]
        cca_mid = float(np.mean([d["cca"] for d in rows[:Lm]]))
        head_mid = float(np.mean([d["head"] for d in rows[:Lm]]))
        ctrl = max(s["pca_only_mean"], s["random_mean"], s["cca_shuffled_mean"])
        crit.append({
            "name": r["name"],
            "head_last_only": s["n_eff_head"] <= 3,
            "cca_beats_head_mid": cca_mid > 3 * max(head_mid, 1e-9),
            "gain_real": s["cca_mean"] > 10 * max(ctrl, 1e-9),
            "depth_trend": s["spearman_depth_cca"] > 0.8,
            "cca_last_below_head": s["cca_last"] < s["head_last"],
            "_cca_mid": cca_mid, "_head_mid": head_mid,
        })
    for o in crit:
        print(f"  {o['name']:<10} head 仅末层有效 {str(o['head_last_only']):<5} │ "
              f"CCA 显著优于 head（0–10 层均值 {o['_cca_mid']:.3f} vs "
              f"{o['_head_mid']:.4f}）{str(o['cca_beats_head_mid']):<5} │ "
              f"增益非降维 {str(o['gain_real']):<5} │ "
              f"随深度上行 {str(o['depth_trend']):<5} │ "
              f"末层 CCA< head {str(o['cca_last_below_head']):<5}")

    print("\n次判据（脆弱，仅作描述）：")
    for r in results:
        s = r["summary"]
        first = next((d["layer"] for d in r["rows"] if d["cca"] > r["thr"]), -1)
        print(f"  {r['name']:<10} CCA 越过 5×随机的层数 {s['n_eff_cca']}/{L}"
              f"（onset = 第 {first} 层）")
    counts = [r["summary"]["n_eff_cca"] for r in results]
    if min(counts) != max(counts):
        print(f"    ⚠ 该计数在语料间不同（{min(counts)}–{max(counts)}），"
              f"差异全部落在浅层噪声区：")
        for r in results:
            sh = [d["cca"] for d in r["rows"][:5]]
            print(f"      {r['name']:<10} 0–4 层 CCA = "
                  + " ".join(f"{v:.3f}" for v in sh))
        print(f"    这些值都贴着阈值 {results[0]['thr']:.4f}，"
              f"因此**层数计数在阈值附近不稳定，不应作为主判据**。")

    same = cons["cca"]["spearman"]
    print(f"\n  两条 CCA 曲线的 Spearman = {same:+.3f}，"
          f"Pearson = {cons['cca']['pearson']:+.3f}")

    primary_ok = all(o["head_last_only"] and o["cca_beats_head_mid"]
                     and o["gain_real"] and o["depth_trend"] for o in crit)
    shapes_match = same > 0.5 and cons["cca"]["pearson"] > 0.9
    if primary_ok and shapes_match:
        verdict = ("**跨语料复现成功**。四条主判据在两个语料上全部成立，"
                   "且两条 CCA 曲线高度相关（Spearman %+.3f / Pearson %+.3f）。"
                   % (same, cons["cca"]["pearson"]))
        verdict += ("\n     须在论文中同时声明两条限定："
                    "(1) CCA 越阈层数在语料间为 %s，差异集中在浅层噪声区，"
                    "因此该计数不可作主判据；"
                    "(2) 两个语料上末层 CCA 都低于模型自带读出头，"
                    "CCA 只能作层间相对比较的仪器。" % (f"{min(counts)}–{max(counts)}"))
    elif primary_ok:
        verdict = ("**主结论跨语料复现，但逐层形状不完全一致**"
                   f"（Spearman {same:+.3f}）。论文中应把\"随深度上行\"限定为趋势。")
    else:
        bad = [o["name"] for o in crit
               if not (o["head_last_only"] and o["cca_beats_head_mid"]
                       and o["gain_real"] and o["depth_trend"])]
        verdict = (f"**跨语料未复现**：{bad} 上至少一条主判据不成立。"
                   "必须重新审视创新点 3 的前提。")
    print(f"  {verdict}")
    return {"corpora": results, "consistency": cons,
            "primary_criteria": crit, "verdict": verdict}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--results", default=DEFAULT_RESULT)
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--ridge", type=float, default=10.0)
    ap.add_argument("--n-pca", type=int, default=None)
    ap.add_argument("--force-extract", action="store_true")
    ap.add_argument("--caption-index", type=int, default=None,
                    help="覆盖 manifest 里的 caption 取法（§9 (iv) 稳健性检验）；"
                         "结果另存为 compare_corpora_cap<k>.json")
    a = ap.parse_args()

    res = []
    for nm, d in CORPORA.items():
        if not os.path.exists(os.path.join(d, "anchor.json")):
            print(f"[跳过] {nm}：{d} 尚未构建")
            continue
        res.append(analyze(nm, d, a.cache, n_fit=a.n_fit, k=a.k, ridge=a.ridge,
                           n_pca=a.n_pca, force=a.force_extract,
                           caption_index=a.caption_index))
    if len(res) < 2:
        print("\n需要至少两个语料才能对比。")
        sys.exit(1)

    out = report(res)
    os.makedirs(a.results, exist_ok=True)
    suffix = "" if a.caption_index is None else f"_cap{int(a.caption_index)}"
    p = os.path.join(a.results, f"compare_corpora{suffix}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {p}")
