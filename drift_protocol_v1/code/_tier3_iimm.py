# -*- coding: utf-8 -*-
"""T3：在既有 checkpoint 上计算 IIMM（Niss et al., ICCV 2025, pp. 2396-2406）。

**0 训练**。读 data/trajectory_feats/<tag>_step<NNNNN>.npz 里的 hvis_l / htxt_l
（模型自身的 CLIP 投影头输出，512 维共享空间；**不是**本文拟合的 CCA 基）。

按论文原文 Eq. 2/3/4：
    S_inter = mean_{i != j} htxt_i . hvis_j          （每图一条 caption，恒等标签）
    S_intra = mean_{i <  j} hvis_i . hvis_j
    IIMM    = 0.5 * (S_inter + S_intra)
官方代码命名相反：metrics.py 里 inter() 算 intra，uniformity_image() 算 inter。

l = 11（末层）为主报层；12 层全算作描述性剖面。
预注册见 notes/28_T3_IIMM对比预注册.md §5。

输出 results/_tier3_iimm.json
"""
import glob
import json
import os
import re
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "data", "trajectory_feats")
OUT = os.path.join(ROOT, "results", "_tier3_iimm.json")


def norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def iimm_layer(hvis, htxt):
    """返回 (S_intra, S_inter, IIMM)。输入会被 L2 归一化。"""
    X = norm(hvis.astype(np.float64))
    Y = norm(htxt.astype(np.float64))
    n = len(X)
    # S_intra：图像-图像非对角均值（等价于官方 inter() 的 tril(k=-1)）
    A = X @ X.T
    iu = np.triu_indices(n, k=1)
    s_intra = float(A[iu].mean())
    # S_inter：图像-文本非匹配对均值（等价于官方 uniformity_image 在恒等标签下）
    B = Y @ X.T                       # (|Y|, |X|)
    B[np.arange(n), np.arange(n)] = np.nan
    s_inter = float(np.nanmean(B))
    return s_intra, s_inter, 0.5 * (s_intra + s_inter)


def steps_for(tag):
    fs = glob.glob(os.path.join(FEAT, f"{tag}_step*.npz"))
    out = []
    for f in fs:
        m = re.search(r"_step(\d+)\.npz$", os.path.basename(f))
        if m:
            out.append((int(m.group(1)), f))
    return sorted(out)


def main():
    rows = json.load(open(os.path.join(ROOT, "results", "_tier3_table.json"),
                         encoding="utf-8"))
    tags = [r["tag"] for r in rows]
    meta = {r["tag"]: r for r in rows}
    print(f"轨迹数 = {len(tags)}（要求 28）")
    assert len(tags) == 28, "轨迹数不是 28"

    result = {}
    missing = []
    t_all = time.time()
    usable = []
    for tag in tags:
        if not steps_for(tag):
            missing.append(tag)
        else:
            usable.append(tag)
    print(f"可用 {len(usable)}/28；缺 npz 的 {len(missing)} 条：{missing}")
    assert len(usable) == 24, f"可用数不是 24 而是 {len(usable)}"

    for k, tag in enumerate(usable, 1):
        st = steps_for(tag)
        rec = {"tag": tag, "steps": [], "iimm_final_layer": [],
               "iimm_profile": [], "s_intra": [], "s_inter": []}
        t0 = time.time()
        for step, path in st:
            z = np.load(path)
            layers = sorted({int(kk.split("_")[1]) for kk in z.files
                             if kk.startswith("hvis_")})
            prof, si, se = [], [], []
            for l in layers:
                a, b, v = iimm_layer(z[f"hvis_{l}"], z[f"htxt_{l}"])
                prof.append(v); si.append(a); se.append(b)
            rec["steps"].append(step)
            rec["iimm_final_layer"].append(prof[-1])
            rec["iimm_profile"].append(prof)
            rec["s_intra"].append(si)
            rec["s_inter"].append(se)
            z.close()
        rec["n_layers"] = len(rec["iimm_profile"][0])
        rec["d_iimm"] = rec["iimm_final_layer"][-1] - rec["iimm_final_layer"][0]
        rec["d_s_intra"] = rec["s_intra"][-1][-1] - rec["s_intra"][0][-1]
        rec["d_s_inter"] = rec["s_inter"][-1][-1] - rec["s_inter"][0][-1]
        m = meta[tag]
        rec["seed"] = m["seed"]; rec["noise"] = m["noise"]
        rec["shuffle_image"] = m["shuffle_image"]
        rec["full_finetune"] = m["full_finetune"]
        rec["dR1"] = m["dR1"]; rec["dDXY"] = m["dDXY"]
        result[tag] = rec
        print(f"[{k:2d}/{len(usable)}] {tag:22s} n_ckpt={len(st):2d} "
              f"IIMM(l=11): {rec['iimm_final_layer'][0]:+.4f} -> "
              f"{rec['iimm_final_layer'][-1]:+.4f}  "
              f"dIIMM={rec['d_iimm']:+.4f}  ({time.time()-t0:.1f}s)")

    json.dump({"missing": missing, "usable": usable, "runs": result},
              open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n总用时 {(time.time()-t_all)/60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
