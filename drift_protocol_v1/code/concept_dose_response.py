"""
concept_dose_response.py
========================
概念空间漂移信号对**噪声强度**的剂量-反应分析。

设计要点
--------
三档噪声率共享**同一组脏类**（dirty_classes 只由 seed 7 决定，与噪声率无关），
因此每一档的 AUC 都建立在同一组 200 个类上 ⇒ **按类配对**，可以直接做
配对差值检验，而不是比较三个独立的 AUC 点。

同时验证"剂量确实生效"：若模型最后的验证集准确率不随噪声率单调下降，
说明注入强度没有真正改变污染程度，后面所有比较都无意义。

检验方法
--------
* AUC：经验估计（脏类 vs 干净类的所有有序对）
* 配对差值：**按类 bootstrap**（重采样 200 个类），在同一重采样内相减以
  保留三档之间的相关结构
* 趋势：Spearman(噪声率, AUC) 与线性斜率（3 点，**描述性**，不作为检验）
* 效应量：Cohen's d（脏类 vs 干净类的标准化分离度）

未做的事：没有对趋势做置换检验——只有 3 个剂量点、每点 1 个模型，
重排剂量标签得到的零分布没有意义。趋势一律按描述性报告。

局限（必须写进论文）
--------------------
每档只有 **1 个模型种子**，因此 bootstrap 只反映**类抽样**变异，不含
**模型种子**变异。种子间 AUC 标准差实测约 0.018 ⇒ 差值必须明显大于
这个量级才可解释。本脚本把它明确定位为**筛选步骤**，不是结论。
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")

# 变体（列名 → concept_space.py 里的键）
VARIANT = "margin"


def load_point(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    tag = d["tag"]
    v = d["variants"][VARIANT]
    # 噪声率：优先读 m1_*.json 的新字段，缺失则按历史事实推断
    mp = os.path.join(RESULT_DIR, f"m1_{tag}.json")
    rate, rate_src = None, "?"
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        if "noise_rate_per_dirty_class" in m:
            rate = float(m["noise_rate_per_dirty_class"])
            rate_src = "m1 json"
        else:
            rate = 0.8                       # 该字段是本次新增的，旧结果都是 0.8
            rate_src = "历史默认"
        m1 = m
    else:
        m1 = {}
    return {"path": path, "tag": tag, "rate": rate, "rate_src": rate_src,
            "scores": np.asarray(v["scores"], dtype=float),
            "auc": float(v["auc_mean_layer"]), "p_perm": float(v["p_perm"]),
            "z": float(v["z"]),
            "last_layer_auc": v.get("last_layer_auc", float("nan")),
            "per_layer_auc": v.get("per_layer_auc", []),
            "n_dirty": int(d["n_dirty"]),
            "n_classes": int(d["n_classes"]),
            "zs_t0": d["zero_shot_acc_t0"],
            "zs_end": d["zero_shot_acc_end"],
            "m1": m1}


def auc_from_scores(scores: np.ndarray, dirty: np.ndarray) -> float:
    pos, neg = scores[dirty], scores[~dirty]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean()
                 + 0.5 * (pos[:, None] == neg[None, :]).mean())


def pair_correct(scores: np.ndarray, dirty: np.ndarray) -> np.ndarray:
    """返回 (n_dirty, n_clean) 的 0/1 矩阵：脏类分数是否高于干净类。"""
    pos, neg = scores[dirty], scores[~dirty]
    return (pos[:, None] > neg[None, :]).astype(float) \
        + 0.5 * (pos[:, None] == neg[None, :])


def main():
    paths = [os.path.join(RESULT_DIR, "concept_space_het_big.json"),
             os.path.join(RESULT_DIR, "concept_space_het_r06.json"),
             os.path.join(RESULT_DIR, "concept_space_het_r095.json")]
    pts = []
    for p in paths:
        if not os.path.exists(p):
            print(f"[跳过] 缺 {os.path.basename(p)}")
            continue
        pts.append(load_point(p))
    if len(pts) < 3:
        print(f"\n只有 {len(pts)} 档可用，需要 3 档才能做剂量-反应。先补齐再跑。")
        return
    pts.sort(key=lambda x: x["rate"])
    n_classes = pts[0]["n_classes"]
    ref = pts[0]["scores"]
    for x in pts[1:]:
        if len(x["scores"]) != len(ref):
            raise SystemExit("类的数量不一致，三档不可比")

    dirty = np.zeros(n_classes, bool)
    dirty[:pts[0]["n_dirty"]] = True          # 占位，下面由文件内容重算
    # 脏类集合必须由 seed 7 复现
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from exp_m1 import dirty_classes
    dirty = np.zeros(n_classes, bool)
    dirty[dirty_classes("HET", n_classes)] = True

    print("=" * 100)
    print(f"概念空间漂移　噪声强度剂量-反应（变体 = {VARIANT}，{n_classes} 类，"
          f"脏类 {dirty.sum()}）")
    print("=" * 100)

    # ---- 0) 剂量是否真的生效 ----
    print("\n[0] 剂量验证：模型确实被污染得更厉害了吗")
    hdr = (f"{'脏类率':>8}{'全局噪声均值':>13}{'验证cls_acc':>13}"
           f"{'锚点类准确率':>13}{'锚点i2t R@1':>12}")
    print(hdr)
    print("-" * len(hdr))
    val_accs = []
    for x in pts:
        m = x["m1"]
        va = m.get("val", {}).get("cls_acc", float("nan"))
        ab = m.get("anchor_bench", {})
        aa = ab.get("class_acc", float("nan"))
        r1 = ab.get("i2t_R@1", float("nan"))
        val_accs.append(va)
        print(f"{x['rate']:>8.2f}{m.get('noise_mean', float('nan')):>13.4f}"
              f"{va:>13.4f}{aa:>13.4f}{r1:>12.4f}")
    mono = all(val_accs[i] >= val_accs[i + 1] for i in range(len(val_accs) - 1))
    print(f"  验证准确率随噪声率单调不增：{mono}"
          f"（{val_accs[0]:.4f} → {val_accs[-1]:.4f}，"
          f"落差 {val_accs[0] - val_accs[-1]:+.4f}）")

    # ---- 1) 各档 AUC ----
    print(f"\n[1] 各档 AUC（层均值，{VARIANT}）")
    hdr = f"{'脏类率':>8}{'AUC':>9}{'置换p':>9}{'z':>7}{'末层AUC':>10}{'零样本@末层':>13}"
    print(hdr)
    print("-" * len(hdr))
    for x in pts:
        print(f"{x['rate']:>8.2f}{x['auc']:>9.4f}{x['p_perm']:>9.4f}"
              f"{x['z']:>7.2f}{x['last_layer_auc']:>10.4f}"
              f"{x['zs_end'][-1]:>13.4f}")
    aucs = np.array([x["auc"] for x in pts])

    # ---- 2) 按类 bootstrap 的配对差值 ----
    print(f"\n[2] 配对比较（同一组脏类 ⇒ 按类重采样 bootstrap，B=4000）")
    B = 4000
    rng = np.random.default_rng(20260630)
    idx_all = np.arange(n_classes)
    pos_idx = np.where(dirty)[0]
    neg_idx = np.where(~dirty)[0]
    boots = {x["rate"]: np.empty(B) for x in pts}
    for b in range(B):
        sel = rng.choice(idx_all, size=n_classes, replace=True)
        pos, neg = sel[dirty[sel]], sel[~dirty[sel]]
        if len(pos) == 0 or len(neg) == 0:
            for x in pts:
                boots[x["rate"]][b] = np.nan
            continue
        for x in pts:
            s = x["scores"]
            boots[x["rate"]][b] = auc_from_scores(
                np.concatenate([s[pos], s[neg]]),
                np.concatenate([np.ones(len(pos), bool),
                                np.zeros(len(neg), bool)]))
    print(f"  {'档位':>14}{'AUC':>9}{'bootstrap 95% CI':>22}")
    for x in pts:
        lo, hi = np.nanpercentile(boots[x["rate"]], [2.5, 97.5])
        print(f"  {x['rate']:>14.2f}{x['auc']:>9.4f}"
              f"{f'[{lo:.4f}, {hi:.4f}]':>22}")

    print(f"\n  配对差值（同一 bootstrap 重采样内相减，相关结构被保留）")
    lo_r, hi_r = pts[0]["rate"], pts[-1]["rate"]
    d_ext = boots[hi_r] - boots[lo_r]
    obs = pts[-1]["auc"] - pts[0]["auc"]
    lo, hi = np.nanpercentile(d_ext, [2.5, 97.5])
    p_one = float(np.nanmean(d_ext <= 0))
    print(f"    最高 − 最低（{hi_r:g} − {lo_r:g}）= {obs:+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]  单侧 p = {p_one:.4f}")
    for i in range(len(pts) - 1):
        a, c = pts[i]["rate"], pts[i + 1]["rate"]
        dd = boots[c] - boots[a]
        o = pts[i + 1]["auc"] - pts[i]["auc"]
        l2, h2 = np.nanpercentile(dd, [2.5, 97.5])
        print(f"    {c:g} − {a:g} = {o:+.4f}  95% CI [{l2:+.4f}, {h2:+.4f}]  "
              f"单侧 p = {float(np.nanmean(dd <= 0)):.4f}")

    # ---- 3) 趋势：逐类分数分离度随剂量的变化 ----
    print(f"\n[3] 趋势检验")
    from scipy.stats import spearmanr
    rho, p_rho = spearmanr([x["rate"] for x in pts], aucs)
    print(f"  Spearman(噪声率, AUC) = {rho:+.4f}，p = {p_rho:.4f}"
          f"（仅 3 点，描述性）")
    # 线性回归斜率（3 点）
    rates = np.array([x["rate"] for x in pts])
    slope = np.polyfit(rates, aucs, 1)[0]
    print(f"  线性斜率 = {slope:+.4f} AUC / 单位噪声率")

    # 每档的"脏类均值 − 干净均值"标准化效应量
    print(f"\n  标准化分离度（Cohen's d，脏类 vs 干净类）：")
    for x in pts:
        s = x["scores"]
        pos, neg = s[dirty], s[~dirty]
        sp = np.sqrt(((len(pos) - 1) * pos.var(ddof=1)
                      + (len(neg) - 1) * neg.var(ddof=1))
                     / (len(pos) + len(neg) - 2))
        d = (pos.mean() - neg.mean()) / sp if sp > 0 else float("nan")
        print(f"    {x['rate']:>6.2f}：d = {d:+.4f}"
              f"（脏 {pos.mean():+.5f} vs 干净 {neg.mean():+.5f}）")

    print(f"\n  逐层 AUC 曲线：")
    for x in pts:
        pl = x["per_layer_auc"]
        print(f"    {x['rate']:>6.2f}：" + " ".join(f"{v:.3f}" for v in pl)
              + f"   末层 {pl[-1]:.4f}")

    # ---- 4) 判定 ----
    print(f"\n{'=' * 100}\n判定\n{'=' * 100}")
    seed_sd = 0.0180
    print(f"1) 剂量是否生效：验证准确率单调不增 = {mono}")
    print(f"2) AUC 是否随剂量单调上升：{bool(np.all(np.diff(aucs) > 0))}"
          f"（{aucs[0]:.4f} → {aucs[-1]:.4f}）")
    print(f"3) 端点差值 {obs:+.4f} vs 种子间标准差参考 {seed_sd:.4f}"
          f"（比值 {obs / seed_sd:+.2f}）")
    if obs > 2 * seed_sd and hi > 0 and all(np.diff(aucs) > 0):
        verdict = ("剂量-反应成立：信号随污染强度增强，"
                   "说明概念维信号是真实的、只是被当前（温和）污染强度压制。")
    elif obs > 0 and all(np.diff(aucs) > 0):
        verdict = ("方向一致但幅度在种子噪声量级内 ⇒ 无法区分"
                   "「信号随剂量增强」与「种子波动」。需要每档补 2–3 个种子。")
    elif obs <= 0:
        verdict = ("**无剂量-反应**：更强污染并未让概念定位更容易 ⇒ "
                   "概念维信号不能靠提高污染强度来救。")
    else:
        verdict = "非单调 ⇒ 先查剂量验证与单层读数是否正常。"
    print(f"   ⇒ {verdict}")

    out = {"variant": VARIANT, "n_classes": n_classes, "n_dirty": int(dirty.sum()),
           "points": [{"rate": x["rate"], "tag": x["tag"], "auc": x["auc"],
                       "p_perm": x["p_perm"],
                       "last_layer_auc": x["last_layer_auc"],
                       "zs_end_last": x["zs_end"][-1],
                       "val_cls_acc": x["m1"].get("val", {}).get("cls_acc"),
                       "anchor_class_acc":
                           x["m1"].get("anchor_bench", {}).get("class_acc")}
                      for x in pts],
           "delta_extreme": float(obs),
           "ci_extreme": [float(lo), float(hi)],
           "p_extreme_one_sided": float(p_one),
           "slope_per_unit_rate": float(slope),
           "dose_effective": bool(mono),
           "monotone": bool(np.all(np.diff(aucs) > 0)),
           "verdict": verdict}
    q = os.path.join(RESULT_DIR, "concept_dose_response.json")
    with open(q, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {q}")


if __name__ == "__main__":
    main()
