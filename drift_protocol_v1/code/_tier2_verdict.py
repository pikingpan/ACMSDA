# -*- coding: utf-8 -*-
"""T2 判定：两个 noisy-correspondence 基线在本文协议下的漂移剖面。

判据逐字取自 notes/27_T2_NC基线对比预注册.md §4（判据写在训练之前）。

  P1  对每个基线 b：3/3 个种子上 r1_i2t_end(b,s) > r1_i2t_end(vanilla,s)。
      PASS 当且仅当两个基线各自 3/3。
      预注册后果：P1 不成立 ⇒ 该基线没起到抗噪作用，P2 的漂移差异
      **不得**被解释为方法差异，只能报阴性 + 还原不到位。

  P2  三个对比 ncr−vanilla / bicro−vanilla / ncr−bicro，各看末检查点
      d_xy 全层均值的配对差：至少一个对比 3/3 同号 ⇒ PASS。
      另**无条件报告** d_xx / d_yy 的同号情况（描述性，不设线）。

  P3  （描述性，不设阈值）把 {vanilla, ncr, bicro} 按 (a) 末检查点
      r1_i2t 的 3 种子均值、(b) 末检查点 d_xy 全层均值的 3 种子均值
      各自排序，报告两个排序是否一致（3 个对象 ⇒ Kendall tau ∈ {-1, -1/3, +1/3, +1}）。
      预注册后果：排序不一致 ⇒ 加强测量—干预鸿沟论证；
                  排序一致 ⇒ 边界证据，必须如实写进 Limitations。

全部为布尔/符号判据，不含任何以 ≤5 点估出的 SD 为分母的硬阈值（notes/10 规则 R6）。

用法： D:\\Code\\Python3\\python.exe -W ignore code\\_tier2_verdict.py
输出： results/_tier2_verdict.txt
"""
from __future__ import annotations

import io
import json
import os
import sys
from itertools import combinations

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")
OUT = os.path.join(RESULT_DIR, "_tier2_verdict.txt")

SEEDS = (20260926, 20260927, 20260928)
SUFFIX = {20260926: "", 20260927: "_s20260927", 20260928: "_s20260928"}
# 臂名 -> tag 前缀
ARMS = {
    "vanilla": "noise70",
    "ncr": "nc_ncr",
    "bicro": "nc_bicro",
}

LINES: list[str] = []


def say(s: str = "") -> None:
    LINES.append(s)
    print(s)


def load(tag: str):
    path = os.path.join(RESULT_DIR, "trajectory_%s.json" % tag)
    if not os.path.isfile(path):
        return None, path
    with io.open(path, encoding="utf-8") as fh:
        return json.load(fh), path


def metrics(d):
    """末检查点的标量读数。d_xy_end = 末检查点 12 层 d_xy 的均值。"""
    tr = d["trajectory"]
    d1 = tr[-1]
    d0 = tr[0]
    x1 = np.asarray(d1["d_xx"], float)
    y1 = np.asarray(d1["d_yy"], float)
    z1 = np.asarray(d1["d_xy"], float)
    return {
        "r1_i2t_end": float(d1["r1_i2t"]),
        "r1_i2t_0": float(d0["r1_i2t"]),
        "r1_t2i_end": float(d1["r1_t2i"]),
        "d_xy_end": float(z1.mean()),
        "d_xx_end": float(x1.mean()),
        "d_yy_end": float(y1.mean()),
        "n_ckpt": len(tr),
        "tag": d.get("tag"),
        "seed": d.get("config", {}).get("seed"),
        "nc_method": d.get("config", {}).get("nc_method") or "",
        "noise": d.get("config", {}).get("noise"),
        "shuffle_image": bool(d.get("config", {}).get("shuffle_image")),
        "full_finetune": bool(d.get("config", {}).get("full_finetune")),
    }


def signs(diffs):
    if not diffs:
        return "无数据", 0
    pos = sum(1 for v in diffs if v > 0)
    neg = sum(1 for v in diffs if v < 0)
    zer = sum(1 for v in diffs if v == 0)
    if pos == len(diffs):
        return "%d/%d 正" % (pos, len(diffs)), +1
    if neg == len(diffs):
        return "%d/%d 负" % (neg, len(diffs)), -1
    return "%d正/%d负/%d零" % (pos, neg, zer), 0


def kendall(a, b):
    """Kendall tau-b 的简化形式；a,b 是同一组对象的排序位置。"""
    n = len(a)
    if n < 2:
        return float("nan")
    conc = disc = 0
    for i, j in combinations(range(n), 2):
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        if s > 0:
            conc += 1
        elif s < 0:
            disc += 1
    tot = conc + disc
    return float(conc - disc) / tot if tot else float("nan")


def main() -> int:
    say("=" * 74)
    say("T2 判定：noisy-correspondence 基线在本文漂移协议下")
    say("判据来源：notes/27_T2_NC基线对比预注册.md §4（跑之前写定）")
    say("=" * 74)

    # ---------- 装载 ----------
    say("")
    say("[0] 装载")
    M: dict[str, dict[int, dict]] = {}
    missing = []
    for arm, pre in ARMS.items():
        M[arm] = {}
        for s in SEEDS:
            tag = pre + SUFFIX[s]
            d, path = load(tag)
            if d is None:
                missing.append(tag)
                say("    MISSING  %-24s (%s)" % (tag, os.path.basename(path)))
                continue
            m = metrics(d)
            if m["nc_method"] != (arm if arm != "vanilla" else ""):
                say("    !! nc_method 不符  %s -> %r" % (tag, m["nc_method"]))
            if m["shuffle_image"] or m["full_finetune"]:
                say("    !! 串臂  %s (shuffle_image=%s full_finetune=%s)"
                    % (tag, m["shuffle_image"], m["full_finetune"]))
            M[arm][s] = m
            say("    ok  %-24s seed=%s  r1_i2t_end=%.4f  d_xy_end=%.4f  n_ckpt=%d"
                % (tag, m["seed"], m["r1_i2t_end"], m["d_xy_end"], m["n_ckpt"]))
    if missing:
        say("")
        say("    ⚠ 缺 %d 个跑：%s" % (len(missing), ", ".join(missing)))

    usable = [s for s in SEEDS
              if all(s in M[a] for a in ARMS)]
    say("")
    say("    两侧都齐的种子 = %s" % (usable,))

    if len(usable) < 3:
        say("")
        say("    ⚠⚠ 只有 %d/3 个种子两侧都齐 ⇒ 预注册判据（要求 3/3）无法执行。"
            % len(usable))
        say("        **不判定**（不是 PASS 也不是 FAIL），先补齐缺跑的轨迹。")
        say("")
        say("=" * 74)
        say("汇总： UNDETERMINED（数据不足 %d/3）" % len(usable))
        say("=" * 74)
        with io.open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(LINES) + "\n")
        print("\n写入 %s" % OUT)
        return 2

    # ---------- P1 ----------
    say("")
    say("-" * 74)
    say("[P1] 实现是否真的起作用（健全性检查）")
    say("     判据：每个基线 3/3 个种子上 r1_i2t_end(b,s) > r1_i2t_end(vanilla,s)")
    say("")
    p1_by_arm = {}
    for arm in ("ncr", "bicro"):
        diffs = []
        say("   %s - vanilla （末检查点 i2t R@1）" % arm)
        for s in usable:
            dv = M[arm][s]["r1_i2t_end"] - M["vanilla"][s]["r1_i2t_end"]
            diffs.append(dv)
            say("      seed %d : %+.4f   (%.4f vs %.4f)"
                % (s, dv, M[arm][s]["r1_i2t_end"], M["vanilla"][s]["r1_i2t_end"]))
        txt, sg = signs(diffs)
        p1_by_arm[arm] = (txt, sg, diffs)
        say("      同号情况：%s   均值 %+.4f" % (txt, float(np.mean(diffs))))
        say("")
    p1_pass = all(p1_by_arm[a][1] == +1 for a in ("ncr", "bicro"))
    say("   >> P1 = %s" % ("PASS" if p1_pass else "FAIL"))
    if not p1_pass:
        say("      预注册后果：至少一个基线在本设定下没有起到抗噪作用；")
        say("      P2 的漂移差异**不得**被解释为方法差异，只能报阴性并说明还原不到位。")

    # ---------- P2 ----------
    say("")
    say("-" * 74)
    say("[P2] 协议能否分辨（核心判据）")
    say("     判据：三个对比的末检查点 d_xy 全层均值配对差，至少一个 3/3 同号")
    say("")
    pairs = [("ncr", "vanilla"), ("bicro", "vanilla"), ("ncr", "bicro")]
    p2_rows = []
    for a, b in pairs:
        say("   %s - %s" % (a, b))
        dz, dx, dy = [], [], []
        for s in usable:
            dz.append(M[a][s]["d_xy_end"] - M[b][s]["d_xy_end"])
            dx.append(M[a][s]["d_xx_end"] - M[b][s]["d_xx_end"])
            dy.append(M[a][s]["d_yy_end"] - M[b][s]["d_yy_end"])
            say("      seed %d : d_xy %+.5f (%0.4f vs %0.4f)   d_xx %+.5f   d_yy %+.5f"
                % (s, dz[-1], M[a][s]["d_xy_end"], M[b][s]["d_xy_end"], dx[-1], dy[-1]))
        tz, sz = signs(dz)
        tx, _ = signs(dx)
        ty, _ = signs(dy)
        say("      d_xy 同号：%s  均值 %+.5f" % (tz, float(np.mean(dz))))
        say("      d_xx 同号：%s（描述性）" % tx)
        say("      d_yy 同号：%s（描述性）" % ty)
        say("")
        p2_rows.append((a, b, tz, sz, float(np.mean(dz))))
    p2_pass = any(r[3] != 0 for r in p2_rows)
    say("   >> P2 = %s" % ("PASS" if p2_pass else "FAIL"))
    hit = [("%s-%s" % (r[0], r[1])) for r in p2_rows if r[3] != 0]
    say("      3/3 同号的对比：%s" % (", ".join(hit) if hit else "无"))

    # ---------- P3 ----------
    say("")
    say("-" * 74)
    say("[P3] 检索排序与漂移排序是否一致（headline，描述性，不设阈值）")
    say("")
    mean_r1 = {a: float(np.mean([M[a][s]["r1_i2t_end"] for s in usable]))
               for a in ARMS}
    mean_dz = {a: float(np.mean([M[a][s]["d_xy_end"] for s in usable]))
               for a in ARMS}
    say("   3 种子均值：")
    say("      arm       r1_i2t_end    d_xy_end")
    for a in ARMS:
        say("      %-8s  %8.4f    %8.4f" % (a, mean_r1[a], mean_dz[a]))
    order_r1 = sorted(ARMS, key=lambda a: -mean_r1[a])
    order_dz = sorted(ARMS, key=lambda a: -mean_dz[a])
    say("")
    say("   按 r1_i2t_end 降序：%s" % " > ".join(order_r1))
    say("   按 d_xy_end  降序：%s" % " > ".join(order_dz))
    pos_r1 = {a: i for i, a in enumerate(order_r1)}
    pos_dz = {a: i for i, a in enumerate(order_dz)}
    tau = kendall([pos_r1[a] for a in ARMS], [pos_dz[a] for a in ARMS])
    say("   Kendall tau(两个排序) = %+.3f" % tau)
    same = abs(tau - 1.0) < 1e-9
    say("   >> 排序%s" % ("一致" if same else "不一致"))
    if same:
        say("      预注册后果：这是对测量—干预鸿沟论证的**边界证据**")
        say("      （在「不同抗噪策略」这条轴上漂移与检索同向），必须如实写入 Limitations。")
    else:
        say("      预注册后果：**加强**本文的测量—干预鸿沟论证（漂移读数不是检索质量的代理）。")

    # ---------- 汇总 ----------
    say("")
    say("=" * 74)
    say("汇总")
    say("   P1 = %s   P2 = %s   P3(tau) = %+.3f" % (
        "PASS" if p1_pass else "FAIL",
        "PASS" if p2_pass else "FAIL", tau))
    if not p1_pass:
        say("   ⚠ P1 未全过 ⇒ P2 的漂移差异不得解释为方法差异（notes/27 §4 P1 预注册后果）。")
    say("   注意：本实验不声称任何性能优势，也**不**进入 §5.1 的三条证据线；")
    say("   它是一个新增的判别效度检验（discriminant validity check）。")
    say("=" * 74)

    with io.open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print("\n写入 %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
