"""
analyze_trajectory.py
=====================
轨迹结果分析（与训练解耦，可反复重跑，不需要 GPU）。

`train_trajectory.py` 里那句判定只找"R@1 相对 t0 几乎没动"的检查点，
漏掉了阈值定律**更贴切的形式**：

    极值型指标（R@K）在若干步后**饱和**，此后不再响应；
    分布型读数（剖面漂移）**在同一段区间里继续上行**。

本脚本对每条轨迹求"R@1 稳定起点"（此后所有检查点都在该值的 ±tol 内），
再看稳定之后漂移还涨了多少。这才是"标准指标看不见漂移"的可检验表述。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
RESULT_DIR = os.path.join(ROOT, "results")

TOL = 0.02          # R@1 视为"未变"的容差
GROW = 1.3          # 稳定后漂移至少还要涨这么多倍才算"指标失灵"


def stabilize_step(traj: list[dict], tol: float = TOL) -> tuple[int, int]:
    """返回 (稳定起点下标, 步数)：此后所有检查点的 R@1(i2t) 都在该点 ±tol 内。"""
    n = len(traj)
    for i in range(n):
        v = traj[i]["r1_i2t"]
        if all(abs(traj[j]["r1_i2t"] - v) <= tol for j in range(i, n)):
            return i, traj[i]["step"]
    return n - 1, traj[-1]["step"]


def summarize(d: dict) -> dict:
    tr, L = d["trajectory"], len(d["trajectory"][0]["d_xy"])
    t0, tN = tr[0], tr[-1]
    i_stab, s_stab = stabilize_step(tr)
    stab = tr[i_stab]

    # 漂移最大的层与最小的层（用最后一个检查点）
    dxy_end = np.array(tN["d_xy"])
    order = np.argsort(-dxy_end)
    # 各层漂移随步数的 Spearman（漂移是否单调累积）
    from scipy.stats import spearmanr
    steps = np.array([r["step"] for r in tr])
    per_layer_rho = [spearmanr(steps, [r["d_xy"][l] for r in tr]).statistic
                     for l in range(L)]

    out = {
        "tag": d["tag"],
        "noise": d["config"]["noise"],
        "seed": d["config"]["seed"],
        # 图像侧打乱变体（train_trajectory.py --shuffle-image）。老结果没有
        # 这个键 ⇒ 默认 False。必须显式带下去：否则"文本侧打乱"与"图像侧打乱"
        # 在 noise 同为 0.7 时会被当成同一个条件平均掉。
        "shuffle_image": bool(d["config"].get("shuffle_image", False)),
        # 参数化臂（train_trajectory.py --full-finetune）。老结果没有这个键
        # ⇒ 默认 False（= LoRA）。**必须显式带下去**：全参臂的 noise 取值与
        # LoRA 臂完全重合（0.0 / 0.7）且用同一批种子，只按 noise 或 (noise, seed)
        # 过滤会把两臂混成同一个条件平均掉。
        "full_finetune": bool(d["config"].get("full_finetune", False)),
        "n_ckpt": len(tr),
        "t0_dxy": t0["d_xy_mean"],
        "end_dxy": tN["d_xy_mean"],
        "t0_dxy_rel": t0.get("d_xy_reliable_mean"),
        "end_dxy_rel": tN.get("d_xy_reliable_mean"),
        "stab_dxy_rel": stab.get("d_xy_reliable_mean"),
        "t0_dxx": t0["d_xx_mean"], "end_dxx": tN["d_xx_mean"],
        "t0_dyy": t0["d_yy_mean"], "end_dyy": tN["d_yy_mean"],
        "r1_i2t_t0": t0["r1_i2t"], "r1_i2t_end": tN["r1_i2t"],
        "r1_i2t_max": float(max(r["r1_i2t"] for r in tr)),
        "r1_t2i_t0": t0["r1_t2i"], "r1_t2i_end": tN["r1_t2i"],
        "r1_t2i_max": float(max(r["r1_t2i"] for r in tr)),
        "self_t0": t0["self_retrieval_last"], "self_end": tN["self_retrieval_last"],
        "self_min": float(min(r["self_retrieval_last"] for r in tr)),
        "layers_t0": t0["n_layers_above_thr"], "layers_end": tN["n_layers_above_thr"],
        "stab_idx": i_stab, "stab_step": s_stab,
        "stab_r1": stab["r1_i2t"], "stab_dxy": stab["d_xy_mean"],
        "grow_after_stab": tN["d_xy_mean"] / max(stab["d_xy_mean"], 1e-12),
        "grow_after_stab_rel": ((tN.get("d_xy_reliable_mean") or 0.0)
                                / max(stab.get("d_xy_reliable_mean") or 1e-12, 1e-12)),
        "dxy_end_per_layer": [float(v) for v in dxy_end],
        "dxx_end_per_layer": [float(v) for v in tN["d_xx"]],
        "dyy_end_per_layer": [float(v) for v in tN["d_yy"]],
        "most_drifted_layers": [int(v) for v in order[:3]],
        "least_drifted_layers": [int(v) for v in order[-3:]],
        # 漂移重心层：比 12 点 Spearman 更稳的形状描述量
        "drift_com": float(np.sum(np.arange(L) * dxy_end) / max(dxy_end.sum(), 1e-12)),
        "drift_com_dxx": float(np.sum(np.arange(L) * np.array(tN["d_xx"]))
                               / max(np.sum(tN["d_xx"]), 1e-12)),
        "drift_com_dyy": float(np.sum(np.arange(L) * np.array(tN["d_yy"]))
                               / max(np.sum(tN["d_yy"]), 1e-12)),
        "per_layer_monotone_rho_mean": float(np.mean(per_layer_rho)),
        "per_layer_monotone_rho_min": float(np.min(per_layer_rho)),
        "L": L,
    }
    # 稳定区间内 R@1 的实际波动范围
    seg = tr[i_stab:]
    out["stab_r1_range"] = [float(min(r["r1_i2t"] for r in seg)),
                            float(max(r["r1_i2t"] for r in seg))]
    # "性能恢复了但表征没回来"：R@1 回到 t0 水平（±tol）时，漂移还剩多少
    # （排除 t0 自身：它当然在容差内）
    back = [r for r in tr[1:] if abs(r["r1_i2t"] - t0["r1_i2t"]) <= TOL]
    if back:
        r = back[-1]
        out["recover_step"] = r["step"]
        out["recover_r1"] = r["r1_i2t"]
        out["recover_dxy"] = r["d_xy_mean"]
        out["recover_dxy_rel"] = r.get("d_xy_reliable_mean")
    return out


def report(s: dict) -> None:
    L = s["L"]
    print(f"\n{'=' * 96}")
    print(f"轨迹 [{s['tag']}]　噪声关联注入 {s['noise']:.0%}　"
          f"{s['n_ckpt']} 个检查点")
    print(f"{'=' * 96}")
    print(f"  零基线      t0 的 D_XY = {s['t0_dxy']:.6f}"
          f"　{'✔ 严格为 0' if s['t0_dxy'] < 1e-6 else '**✘ 非 0，参考系被污染**'}")
    print(f"  漂移        三分量 t0 → 末：")
    print(f"                D_XY {s['t0_dxy']:.4f} → {s['end_dxy']:.4f}"
          f"　D_XX {s['t0_dxx']:.4f} → {s['end_dxx']:.4f}"
          f"　D_YY {s['t0_dyy']:.4f} → {s['end_dyy']:.4f}")
    print(f"  标准指标    R@1(i2t) {s['r1_i2t_t0']:.3f} → {s['r1_i2t_end']:.3f}"
          f"（峰值 {s['r1_i2t_max']:.3f}）　"
          f"R@1(t2i) {s['r1_t2i_t0']:.3f} → {s['r1_t2i_end']:.3f}"
          f"（峰值 {s['r1_t2i_max']:.3f}）")
    print(f"  守卫        自检索 {s['self_t0']:.3f} → {s['self_end']:.3f}"
          f"　可解释层 {s['layers_t0']}/{L} → {s['layers_end']}/{L}")
    print(f"  R@1 稳定点  第 {s['stab_step']} 步（R@1={s['stab_r1']:.3f}，"
          f"此后全程落在 {s['stab_r1_range'][0]:.3f}–{s['stab_r1_range'][1]:.3f}）")
    print(f"  稳定后漂移  D_XY {s['stab_dxy']:.4f} → {s['end_dxy']:.4f}"
          f"（×{s['grow_after_stab']:.2f}）")
    if s.get("stab_dxy_rel") and s.get("end_dxy_rel"):
        print(f"  **门控受限**（仅 >5×随机的层）D_XY 稳定后 "
              f"{s['stab_dxy_rel']:.4f} → {s['end_dxy_rel']:.4f}"
              f"（×{s['grow_after_stab_rel']:.2f}）"
              f"　可解释层 {s['layers_t0']} → {s['layers_end']}")
    print(f"  逐层累积    Spearman(步数, 该层 D_XY) 均值 "
          f"{s['per_layer_monotone_rho_mean']:+.3f}"
          f"（最小 {s['per_layer_monotone_rho_min']:+.3f}）")
    print(f"  漂移最多层  {s['most_drifted_layers']}"
          f"　漂移最少层 {s['least_drifted_layers']}")
    print(f"  漂移重心层  D_XY {s['drift_com']:.2f}"
          f"　D_XX {s['drift_com_dxx']:.2f}"
          f"　D_YY {s['drift_com_dyy']:.2f}"
          f"（0=最浅，{L - 1}=最深；均匀则为 {(L - 1) / 2:.1f}）")
    print("  末检查点逐层  D_XY: " + " ".join(f"{v:.3f}"
                                             for v in s["dxy_end_per_layer"]))
    print("                D_XX: " + " ".join(f"{v:.3f}"
                                             for v in s["dxx_end_per_layer"]))
    print("                D_YY: " + " ".join(f"{v:.3f}"
                                             for v in s["dyy_end_per_layer"]))
    dxx, dxy = s["dxx_end_per_layer"], s["dxy_end_per_layer"]
    from scipy.stats import spearmanr as _sp
    r_xx_xy = _sp(dxx, dxy).statistic
    if r_xx_xy < -0.3:
        verdict_red = "→ 两者深度剖面**近乎相反**，三分量不冗余"
    elif abs(r_xx_xy) <= 0.3:
        verdict_red = "→ 两者深度剖面无关联，三分量不冗余"
    elif r_xx_xy > 0.6:
        verdict_red = "→ 两者深度剖面形状接近，**存在冗余嫌疑，需说明**"
    else:
        verdict_red = "→ 中等相关"
    print(f"  三分量是否冗余：Spearman(D_XX 剖面, D_XY 剖面) = {r_xx_xy:+.3f}　{verdict_red}")
    if "recover_step" in s:
        print(f"  性能恢复点  第 {s['recover_step']} 步 R@1 回到 t0±{TOL}"
              f"（{s['recover_r1']:.3f} vs t0 {s['r1_i2t_t0']:.3f}），"
              f"此时 D_XY 仍为 {s['recover_dxy']:.4f}"
              f"（门控受限 {s.get('recover_dxy_rel') or float('nan'):.4f}）")
    ok = s["grow_after_stab"] >= GROW
    print(f"  → 阈值定律：R@1 饱和后漂移仍涨 ×{s['grow_after_stab']:.2f} "
          f"{'**成立**' if ok else '（未达 ×%.1f，此配置下不显现）' % GROW}")


def cross(summaries: list[dict]) -> None:
    from scipy.stats import spearmanr

    if len(summaries) < 2:
        return
    print(f"\n{'=' * 96}\n跨条件对比\n{'=' * 96}")
    print(f"{'条件':<20}{'噪声':>7}{'R@1@t0':>9}{'R@1峰值':>10}{'R@1末':>9}"
          f"{'D_XY末':>9}{'门控D_XY':>10}{'D_XX末':>9}{'D_YY末':>9}"
          f"{'重心层':>8}{'自检索末':>10}")
    print("-" * 104)
    for s in summaries:
        rel = s.get("end_dxy_rel")
        print(f"{s['tag']:<20}{s['noise']:>7.0%}{s['r1_i2t_t0']:>9.3f}"
              f"{s['r1_i2t_max']:>10.3f}{s['r1_i2t_end']:>9.3f}"
              f"{s['end_dxy']:>9.4f}"
              f"{(f'{rel:.4f}' if rel else '—'):>10}"
              f"{s['end_dxx']:>9.4f}{s['end_dyy']:>9.4f}"
              f"{s['drift_com']:>8.2f}{s['self_end']:>10.3f}")
    print("-" * 104)
    for s in summaries:
        print(f"  [{s['tag']:<20}] R@1 峰值→末 {s['r1_i2t_max'] - s['r1_i2t_end']:+.3f}；"
              f"D_XY 0 → {s['end_dxy']:.4f}；"
              f"逐层累积 ρ̄ {s['per_layer_monotone_rho_mean']:+.3f}；"
              f"自检索 {s['self_min']:.3f}–{s['self_end']:.3f}")

    # ---- 按噪声条件分组，检验种内一致性 ----
    # 键是 (噪声强度, 是否图像侧打乱, 是否全参微调) —— **不是一个标量**。
    # 加入图像侧变体之后，只按 noise 分组会把两种扰动混成一个条件；
    # 加入全参微调臂（实验 F）之后，只按 (noise, shuffle_image) 分组会把
    # 两臂混成一个条件——两臂的 noise 取值与种子完全重合。
    groups: dict[tuple, list[dict]] = {}
    for s in summaries:
        groups.setdefault((s["noise"], s["shuffle_image"], s["full_finetune"]),
                          []).append(s)

    print(f"\n{'=' * 96}\n种内一致性（同条件不同种子）\n{'=' * 96}")
    for (noise, shuf, full), g in sorted(groups.items()):
        side = ("无扰动" if noise == 0.0
                else ("图像侧打乱" if shuf else "文本侧打乱"))
        arm = "全参微调" if full else "LoRA"
        print(f"\n  噪声 {noise:.0%}（{side}）　臂 {arm}　{len(g)} 个种子")
        dx = [s["end_dxy"] for s in g]
        com = [s["drift_com"] for s in g]
        r1 = [s["r1_i2t_end"] for s in g]
        print(f"    D_XY 末值   {np.mean(dx):.4f} ± {np.std(dx):.4f}"
              f"（{min(dx):.4f}–{max(dx):.4f}）")
        print(f"    漂移重心层  {np.mean(com):.2f} ± {np.std(com):.2f}"
              f"（{min(com):.2f}–{max(com):.2f}）")
        print(f"    R@1(i2t) 末 {np.mean(r1):.3f} ± {np.std(r1):.3f}")
        for key, lab in (("drift_com", "D_XY 重心"),
                         ("drift_com_dxx", "D_XX 重心"),
                         ("drift_com_dyy", "D_YY 重心")):
            v = [s[key] for s in g]
            print(f"    {lab}层   {np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}"
                  f"（{min(v):.2f}–{max(v):.2f}）")
        # 跨模态 vs 单模态的深度不对称：三个组分各自的重心差
        gx = np.array([s["drift_com_dxx"] for s in g])
        gy = np.array([s["drift_com_dyy"] for s in g])
        gxy = np.array([s["drift_com"] for s in g])
        print(f"    **D_XX 重心 − D_XY 重心 = {(gx - gxy).mean():+.2f} 层**"
              f"（每种子的差 {np.round(gx - gxy, 2).tolist()}，"
              f"符号{''.join('+' if v > 0 else '-' for v in (gx - gxy))}）")
        print(f"    D_YY 重心 − D_XY 重心 = {(gy - gxy).mean():+.2f} 层"
              f"（{np.round(gy - gxy, 2).tolist()}）")
        if len(g) >= 2:
            sps = []
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    sp = spearmanr(g[i]["dxy_end_per_layer"],
                                   g[j]["dxy_end_per_layer"]).statistic
                    sps.append(sp)
            print(f"    **逐层剖面跨种子 Spearman** {np.mean(sps):+.3f}"
                  f"（{min(sps):+.3f}–{max(sps):+.3f}）"
                  f"　{'✅ 剖面形状可复现' if np.mean(sps) > 0.5 else '⚠ 剖面形状跨种子不稳定'}")

    # ---- 跨条件：同种子配对比较 ----
    if len(groups) >= 2:
        keys = sorted(groups)
        # 参照组 = 无扰动（noise == 0）；被测组 = 其余每一档，**逐对**打印。
        #
        # 不要回到 `groups[keys[0]] vs groups[keys[1]]` 的旧写法：那是在只有
        # clean 与 noise70 两个档时才成立的巧合。noise sweep 加入 0.3/0.5/0.9
        # 之后，keys[0]/keys[1] 会静默变成 "clean vs 最低噪声"，而表头毫无提示，
        # 读数会被误当成 clean vs 70%。改档位就改结论的写法一律不要。
        base_keys = [k for k in keys if k[0] == 0.0]
        prim_keys = [k for k in keys if k[0] != 0.0]
        print(f"\n{'=' * 96}\n跨条件配对比较（同种子）\n{'=' * 96}")
        print(f"  参照组 {len(base_keys)} 个（无扰动）　被测组 {len(prim_keys)} 个")
        if not base_keys:
            print("  没有 noise=0 的参照组，跳过配对。")

        def _pair_report(bk, pk):
            """打印 [bk] → [pk] 这一对的配对读数；无可配对种子时返回 False。"""
            pairs = []
            for a in groups[bk]:
                for b in groups[pk]:
                    # 按 config 里的 seed 配对，而不是靠 tag 命名
                    if a["seed"] != b["seed"]:
                        continue
                    pa, pb = (np.array(a["dxy_end_per_layer"]),
                              np.array(b["dxy_end_per_layer"]))
                    sp = spearmanr(pa, pb)
                    pairs.append({
                        "seed": a["seed"],
                        "scalar_ratio": b["end_dxy"] / max(a["end_dxy"], 1e-12),
                        "profile_spearman": float(sp.statistic),
                        "profile_p": float(sp.pvalue),
                        "com_clean": a["drift_com"], "com_noise": b["drift_com"],
                        "com_shift": b["drift_com"] - a["drift_com"],
                        "r1_delta": b["r1_i2t_end"] - a["r1_i2t_end"],
                    })
            if not pairs:
                return False
            la = "无扰动" if bk[0] == 0.0 else f"噪声 {bk[0]:.0%}"
            lb = ("无扰动" if pk[0] == 0.0 else
                  f"噪声 {pk[0]:.0%}／{'图像侧' if pk[1] else '文本侧'}打乱")
            print(f"\n  ---- [{la}] → [{lb}]　{len(pairs)} 对种子 ----")
            print(f"{'种子':>12}{'标量比':>9}{'剖面ρ':>9}{'p':>8}"
                  f"{'重心(参照)':>13}{'重心(被测)':>13}{'重心位移':>10}{'ΔR@1':>8}")
            print("-" * 84)
            for p in pairs:
                print(f"{p['seed']:>12}{p['scalar_ratio']:>9.2f}"
                      f"{p['profile_spearman']:>9.3f}{p['profile_p']:>8.3f}"
                      f"{p['com_clean']:>13.2f}{p['com_noise']:>13.2f}"
                      f"{p['com_shift']:>+10.2f}{p['r1_delta']:>+8.3f}")
            print("-" * 84)
            sr = np.mean([p["scalar_ratio"] for p in pairs])
            ps = np.mean([p["profile_spearman"] for p in pairs])
            d = np.array([p["com_shift"] for p in pairs])
            cs = d.mean()
            nsig = sum(p["profile_p"] < 0.05 for p in pairs)
            print(f"  平均标量比 = {sr:.2f}×　平均剖面 Spearman = {ps:+.3f}"
                  f"　平均重心位移 = {cs:+.2f} 层")
            print(f"  剖面 Spearman 达 p<0.05 的种子数：{nsig}/{len(pairs)}")

            # 配对检验：同一 seed 下两个条件的重心层之差。
            # 种子的作用是控制 LoRA 初始化与数据/ caption 采样顺序，
            # 因此同 seed 的两个条件是可配对的。
            from scipy import stats as _st
            pv = float("nan")
            if len(d) >= 2:
                t, pv = _st.ttest_rel(
                    [p["com_noise"] for p in pairs],
                    [p["com_clean"] for p in pairs])
                signs = "".join("+" if v > 0 else "-" for v in d)
                print(f"  重心位移配对 t 检验：均值 {cs:+.3f} ± "
                      f"{d.std(ddof=1):.3f} 层，t = {t:.2f}，p = {pv:.3f}"
                      f"　符号 {signs}（{len(d)} 对）")
                # 组内标准差作参照：位移 / 组内波动。
                # 只用**本次配对的两个组**：groups.values() 是全体池子，档位
                # 一多，池子标准差会掺进与本次比较无关的档位，参照就失义了。
                com_sd = np.mean([np.std([x["drift_com"] for x in g], ddof=1)
                                  for g in (groups[bk], groups[pk])
                                  if len(g) > 1])
                if np.isfinite(com_sd) and com_sd > 0:
                    print(f"  位移 / 种内波动 = {abs(cs) / com_sd:.1f}×"
                          f"（种内标准差 {com_sd:.3f} 层）")

            verdicts = []
            if nsig >= max(2, (len(pairs) + 1) // 2):
                verdicts.append("逐层剖面形状的条件间差异**可复现**")
            else:
                verdicts.append(f"逐层剖面**形状**的条件间差异**未复现**"
                                f"（平均 {ps:+.3f}，0/{len(pairs)} 达显著）；"
                                f"单种子看到的强差异是噪声")
            if len(d) >= 2 and pv < 0.05 and (d > 0).all():
                verdicts.append(f"但**漂移重心的位移可复现**"
                                f"（{cs:+.2f} 层，p={pv:.3f}，{len(d)} 个种子里符号全同）")
            else:
                verdicts.append("漂移重心的位移也未达显著，层定位的增量尚不能断言")
            print("  ⇒ " + "；\n     ".join(verdicts))
            return True

        n_report = 0
        for bk in base_keys:
            for pk in prim_keys:
                if _pair_report(bk, pk):
                    n_report += 1
        if n_report == 0:
            print("  未能配对（tag 命名需含 _s<seed>）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=RESULT_DIR)
    ap.add_argument("--tags", default="",
                    help="逗号分隔的 tag，默认分析全部 trajectory_*.json")
    a = ap.parse_args()

    if a.tags:
        files = [os.path.join(a.results, f"trajectory_{t}.json")
                 for t in a.tags.split(",")]
    else:
        files = sorted(p for p in glob.glob(os.path.join(a.results,
                                                        "trajectory_*.json"))
                       if "smoke" not in p and "summary" not in p)
    if not files:
        print("没有找到轨迹结果。先跑 train_trajectory.py。")
        sys.exit(1)

    summaries = []
    for p in files:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        s = summarize(d)
        report(s)
        summaries.append(s)

    cross(summaries)
    out = os.path.join(a.results, "trajectory_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {out}")
