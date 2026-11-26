"""
exp_m1_report.py
================
EXP-M1 结果汇总与判定（纯 CPU）。

判定的逻辑
----------
1. **单层消融**给出 $\Delta_l$ = 只在该层加压对齐时，相对 $\lambda\equiv0$ 的指标变化。
2. 若 $\max_l\Delta_l>0$ 且 $\min_l\Delta_l<0$（**收益异质**），则
   **任何**单一标量 $\lambda$ 都不可能达到逐层最优——因为标量只能选一个符号。
   这是"局部化优于全局"的**构造性证明**，不依赖具体方法。
3. 再看漂移导出的 $\lambda$（L / LC）是否**把权重放对了地方**：
   比较它与消融给出的最优/最差层。
4. **HOM 是 H0 对照**：漂移同质时，LC 不应优于 G。
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
RESULT_DIR = os.path.join(ROOT, "results")

METRICS = ["val_cls", "anc_cls", "anc_r1"]


def _one_layer(d: dict):
    """兼容早期没写 one_layer 字段的运行：从 tag 里解析。"""
    if d.get("one_layer") is not None:
        return int(d["one_layer"])
    import re
    m = re.match(r"abl_L(\d+)$", d["tag"])
    return int(m.group(1)) if m else None


def load_all() -> list[dict]:
    rows = []
    for p in sorted(glob.glob(os.path.join(RESULT_DIR, "m1_*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        d["val_cls"] = d["val"]["cls_acc"]
        d["val_r1"] = d["val"]["r1_i2t"]
        d["anc_cls"] = d["anchor_bench"].get("class_acc", float("nan"))
        d["anc_r1"] = d["anchor_bench"]["i2t_R@1"]
        d["anc_r5"] = d["anchor_bench"]["i2t_R@5"]
        d["one_layer"] = _one_layer(d)
        rows.append(d)
    return rows


def baseline(rows: list[dict], condition: str, metric: str,
             epochs: int | None = None) -> float:
    """λ≡0 的同一条件基线（优先取 epochs 相同的）。"""
    cand = [d for d in rows if d["condition"] == condition and d["value"] == 0
            and d["scheme"] == "G"]
    if epochs is not None:
        same = [d for d in cand if d["epochs"] == epochs]
        if same:
            cand = same
    if not cand:
        return float("nan")
    return float(np.mean([d[metric] for d in cand]))


def main():
    rows = load_all()
    if not rows:
        print("没有 m1_*.json")
        return

    print("=" * 108)
    print("全部 EXP-M1 运行")
    print("=" * 108)
    hdr = (f"{'tag':<16}{'cond':>5}{'scheme':>7}{'value':>7}{'oneL':>5}{'ep':>4}"
           f"{'secs':>6}{'val_cls':>9}{'val_r1':>9}{'anc_cls':>9}{'anc_R@1':>9}"
           f"{'anc_R@5':>9}")
    print(hdr)
    print("-" * len(hdr))
    for d in sorted(rows, key=lambda x: (x["condition"], x["scheme"],
                                         x.get("value", 0))):
        ol = d.get("one_layer")
        print(f"{d['tag']:<16}{d['condition']:>5}{d['scheme']:>7}"
              f"{d['value']:>7.1f}{(ol if ol is not None else -1):>5}"
              f"{d['epochs']:>4}{d['seconds']:>6.0f}"
              f"{d['val_cls']:>9.4f}{d['val_r1']:>9.4f}"
              f"{d['anc_cls']:>9.4f}{d['anc_r1']:>9.4f}{d['anc_r5']:>9.4f}")
    print("-" * len(hdr))

    # ---------------- 单层消融 ----------------
    abl = [d for d in rows if d["scheme"] == "ONE"]
    if abl:
        ep = max(d["epochs"] for d in abl)
        abl = [d for d in abl if d["epochs"] == ep]
        base = {m: baseline(rows, "HET", m, epochs=ep) for m in METRICS}
        print(f"\n{'=' * 108}")
        print(f"单层消融（λ 只加在一层 = {abl[0]['value']:.0f}，{ep} epoch）"
              f"　基线 λ≡0："
              + "　".join(f"{m}={base[m]:.4f}" for m in METRICS))
        print(f"{'=' * 108}")
        cur = {}
        for d in sorted(abl, key=lambda x: x["one_layer"]):
            cur[int(d["one_layer"])] = {m: d[m] - base[m] for m in METRICS}
        L = len(cur)
        print(f"{'层':>4}" + "".join(f"{m + ' Δ':>12}" for m in METRICS))
        print("-" * (4 + 12 * len(METRICS)))
        for l in range(L):
            print(f"{l:>4}" + "".join(f"{cur[l][m]:>+12.4f}" for m in METRICS))
        print("-" * (4 + 12 * len(METRICS)))

        print(f"\n{'=' * 108}\n判定 1：逐层收益是否异质\n{'=' * 108}")
        for m in METRICS:
            v = np.array([cur[l][m] for l in range(L)])
            pos = [l for l in range(L) if v[l] > 0]
            neg = [l for l in range(L) if v[l] < 0]
            print(f"  {m:<9} 正收益层 {pos if pos else '无'}")
            print(f"  {'':<9} 负收益层 {neg if neg else '无'}"
                  f"　最好 {v.max():+.4f}@层{int(v.argmax())}"
                  f"　最差 {v.min():+.4f}@层{int(v.argmin())}")
            if pos and neg:
                best_single = max(v)          # 最优"只压一层"
                best_global = 0.0             # 全局 λ 的最优是 λ=0（见 G 网格）
                print(f"  {'':<9} ⇒ **异质**：最优单层 {best_single:+.4f} 优于"
                      f"任何全局 λ（全局最优 {best_global:+.4f}）")
                print(f"  {'':<9}    且 oracle 逐层组合的上界 "
                      f"{np.clip(v, 0, None).sum():+.4f} > 0")
            else:
                print(f"  {'':<9} ⇒ 收益同号，局部化在本指标上无构造性优势")
        print("\n  注：全局 λ 的网格结论来自 G0/G3 等运行的实测，"
              "上表把 0 当作其最优值——"
              "若 G 网格里存在 λ>0 优于 0，需据此修正。")

    # ---------------- G / L / LC 对比 ----------------
    print(f"\n{'=' * 108}\n判定 2：G（网格最优全局）vs L（逐层）vs LC（逐层×概念）\n{'=' * 108}")
    for cond in sorted({d["condition"] for d in rows}):
        sub = [d for d in rows if d["condition"] == cond]
        print(f"\n  条件 {cond}")
        for sch in ("G", "L", "LC"):
            s = [d for d in sub if d["scheme"] == sch]
            if not s:
                continue
            best = max(s, key=lambda d: d["val_cls"])
            print(f"    {sch:<3} 最优 value={best['value']:>5.1f}  "
                  f"val_cls={best['val_cls']:.4f}  val_r1={best['val_r1']:.4f}  "
                  f"锚点 cls={best['anc_cls']:.4f}  R@1={best['anc_r1']:.4f}  "
                  f"（tag={best['tag']}）")

    print(f"\n{'=' * 108}\n注：λ 网格只看 val_cls；锚点集是最终报告用，未参与调参。")
    print("    L/LC 的漂移来自 concept_drift_*.json（由 λ≡0 的 pilot 测出）。")
    print(f"{'=' * 108}")


if __name__ == "__main__":
    main()
