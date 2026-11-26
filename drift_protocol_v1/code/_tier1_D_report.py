# -*- coding: utf-8 -*-
"""第一梯队实验 D（caption 稳健性）的汇总报告。

§9 (iv) 现在写的是 "a single title per image (n=1000 anchor pairs)"。D 把锚点文本
换成同一张图的另外 4 条 caption（`--caption-index 1..4`），问的是：
**论文里那些结论是 caption 取法的性质，还是漂移/表示的性质？**

判据（**在数据到达之前写定**，见下 `CRITERIA`）：
D 只检验**已经写进论文的定性结论**能否在 5 种 caption 取法上全部成立。`primary_criteria`
本来就是布尔量，所以这条判据**不需要任何阈值**——这正是 §8 规则 R5 要求的形态。
两个头条数字（逐语料 Spearman、跨语料一致性）只报**极差**，不设通过线。

用法：
    python -W ignore code\\_tier1_D_report.py
只读 `results/`，不写任何结果文件（表格与正文由人写）。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

CAPS = (0, 1, 2, 3, 4)

# 预注册：四条主判据 × 5 种 caption 取法，全部必须为 True；任一为 False 即"未通过"。
CRITERIA = ("head_last_only", "cca_beats_head_mid", "gain_real", "depth_trend")

# 只报极差、不设通过线的两个头条数字。
RANGE_METRICS = (
    ("逐语料 Spearman(depth, CCA)  COCO", lambda ee, cc: cc["corpora"][0]["summary"]["spearman_depth_cca"]),
    ("逐语料 Spearman(depth, CCA)  Flickr", lambda ee, cc: cc["corpora"][1]["summary"]["spearman_depth_cca"]),
    ("跨语料 Spearman（两条 CCA 曲线）", lambda ee, cc: cc["consistency"]["cca"]["spearman"]),
    ("跨语料 Pearson（两条 CCA 曲线）", lambda ee, cc: cc["consistency"]["cca"]["pearson"]),
    ("末层 native head  i2t R@1", lambda ee, cc: ee["benchmark_last_layer_head"]["i2t_R@1"]),
    ("CCA 越阈层数（COCO）", lambda ee, cc: cc["corpora"][0]["summary"]["n_eff_cca"]),
    ("CCA 越阈层数（Flickr30K）", lambda ee, cc: cc["corpora"][1]["summary"]["n_eff_cca"]),
)


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    print("=" * 96)
    print("第一梯队实验 D — caption 取法稳健性（5 档 × 2 脚本 = 10 次）")
    print("=" * 96)

    ee, cc, missing = {}, {}, []
    for k in CAPS:
        pe = os.path.join(RES, f"exp_real_anchor_cap{k}.json")
        pc = os.path.join(RES, f"compare_corpora_cap{k}.json")
        if os.path.exists(pe) and os.path.exists(pc):
            ee[k], cc[k] = jload(pe), jload(pc)
        else:
            missing.append((k, os.path.exists(pe), os.path.exists(pc)))

    have = sorted(ee)
    print(f"落地 {len(have)}/{len(CAPS)} 档：{have}")
    if missing:
        for k, a, b in missing:
            print(f"  待数据 caption #{k}：exp_real_anchor={'有' if a else '无'}  "
                  f"compare_corpora={'有' if b else '无'}")
    if not have:
        print("\n⇒ 尚无任何一档落地，无法判读。\n")
        return 0

    # ---------------------------------------------------------------- 基线复现
    print("\n" + "-" * 96)
    print("[1] 基线复现检验：caption #0 用 --force-extract 重跑，是否复现既有读数")
    print("-" * 96)
    if 0 in ee:
        old_e = jload(os.path.join(RES, "exp_real_anchor.json"))
        old_c = jload(os.path.join(RES, "compare_corpora.json"))
        pairs = [
            ("末层 head i2t R@1",
             old_e["benchmark_last_layer_head"]["i2t_R@1"],
             ee[0]["benchmark_last_layer_head"]["i2t_R@1"]),
            ("COCO Spearman(depth, CCA)",
             old_c["corpora"][0]["summary"]["spearman_depth_cca"],
             cc[0]["corpora"][0]["summary"]["spearman_depth_cca"]),
            ("跨语料 Pearson",
             old_c["consistency"]["cca"]["pearson"],
             cc[0]["consistency"]["cca"]["pearson"]),
        ]
        ok = True
        for name, a, b in pairs:
            d = abs(float(a) - float(b))
            flag = "OK " if d < 1e-9 else "!! "
            ok &= d < 1e-9
            print(f"  [{flag}] {name}: 既有 {a!r}  重跑 {b!r}  |diff|={d:.3e}")
        print("  ⇒ 基线复现" + ("通过（下面各档的差异只能归因于 caption）" if ok
                              else "**未通过**：先查清这一点，caption 的效果无从判读"))
    else:
        print("  caption #0 尚未落地")

    # ---------------------------------------------------------------- 逐档判据
    print("\n" + "-" * 96)
    print("[2] 逐档：四条主判据（预注册：5 档必须全为 True）")
    print("-" * 96)
    hdr = "  caption | " + " | ".join(f"{c:<16}" for c in CRITERIA) + " | 结论"
    print(hdr)
    allpass = True
    for k in have:
        vals = []
        row_ok = True
        for name in CRITERIA:
            pc = cc[k]["primary_criteria"]
            v = all(bool(rec.get(name)) for rec in pc)
            row_ok &= v
            vals.append(f"{str(v):<16}")
        allpass &= row_ok
        print(f"  #{k:<7} | " + " | ".join(vals) + f" | {'通过' if row_ok else '未通过'}")
    print(f"\n  ⇒ 预注册判据：{'**全部通过**（两条语料的四条主判据在 5 档 caption 上均成立）' if allpass else '**有档未通过**'}")

    # ---------------------------------------------------------------- 极差
    print("\n" + "-" * 96)
    print("[3] 头条数字的 caption 间极差（不设通过线，只报数）")
    print("-" * 96)
    for name, fn in RANGE_METRICS:
        vs = [float(fn(ee[k], cc[k])) for k in have]
        lo, hi = min(vs), max(vs)
        rng = hi - lo
        mid = sum(vs) / len(vs)
        rel = (rng / abs(mid) * 100.0) if mid else float("nan")
        print(f"  {name:<34} " + " ".join(f"{v:+.4f}" for v in vs) +
              f"  | 极差 {rng:.4f}（{rel:.2f}% of mean）")

    print("\n" + "-" * 96)
    print("[4] 一句话结论（把数字填进去，勿改判据）")
    print("-" * 96)
    print(f"  caption 取法 5 档（#0–#4）下，{'四条' if allpass else '部分'}主判据"
          f"{'全部' if allpass else '未全部'}成立；")
    print("  ⇒ 论文 §9 (iv) 的 'single caption' 由 limitation 变为"
          f"{'已检验的稳健性声明' if allpass else '一个**仍然成立**的 limitation（有档翻转）'}。")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
