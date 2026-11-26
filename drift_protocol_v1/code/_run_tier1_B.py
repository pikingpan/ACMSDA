"""
_run_tier1_B.py —— 第一梯队实验 B：**图像侧打乱**对照，可断点续跑。

对应论文 v0.9 §9 (iii) 的后半句："a noise-rate sweep and image-shuffled
variants are needed"。

设计：**与已有的 noise70（文本侧打乱）逐种子配对**
----------------------------------------------------
噪声强度、种子集、其余一切超参都与已有的 3 次 `noise70` 完全相同，只把注入
换到图像侧 ⇒ 逐种子的差

    Δ(l) = D_XY^{图像侧}(l) − D_XY^{文本侧}(l)

就是"把错配打到另一侧"的净效应，**没有别的变量在动**。这比另跑一档噪声更能
说明问题：它回答的是"这个现象是 caption 侧的，还是任意错配都会出现的"。

tag 用 `imgn70*`。**注意 `analyze_trajectory.py` 现在按 (noise, shuffle_image)
分组**，所以这 3 次不会混进 noise70 的 6 条曲线里。

前置条件：`code/_add_shuffle_image.py` 必须先跑过（本脚本会检查 config 键）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
ROOT = os.path.dirname(_HERE)
RESULT_DIR = os.path.join(ROOT, "results")
SCRIPT = os.path.join(_HERE, "train_trajectory.py")
LOG = os.path.join(RESULT_DIR, "_tier1_B.log")

NEED_KEYS = ("tag", "config", "trajectory")

# ---- 协议锚（**必须显式传给 train_trajectory.py**）--------------------------
# 与 _run_tier1_CA.py 同一事故：train_trajectory.py 的 argparse 默认值是
# --epochs 20 --ckpt-every 40，而论文 §6.3 与既有 6 次参考跑用的是
# 16 epochs / 48 步一个 checkpoint（= notes/10_漂移评测协议v1.md:361-362）。
# 2026-10-02 03:5x 发现本驱动只传了 --noise/--seed/--tag/--shuffle-image，
# 静默落到默认值 ⇒ 20 epochs。协议不对的运行**与参考跑无法配对**，作废重跑。
PROTO = {"epochs": 16, "ckpt_every": 48}
PROTO_ARGS = ("--epochs", "16", "--ckpt-every", "48")
NOISE = 0.7
SEEDS = (20260926, 20260927, 20260928)


def build_jobs() -> list[tuple[float, int, str]]:
    return [(NOISE, sd, "imgn70" if sd == SEEDS[0] else f"imgn70_s{sd}")
            for sd in SEEDS]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def valid(path: str) -> bool:
    """完成、是图像侧打乱、**且协议正确**才算数（理由同 _run_tier1_CA.valid）。"""
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return False
    if not (all(k in d for k in NEED_KEYS) and len(d.get("trajectory") or []) > 1):
        return False
    c = d.get("config") or {}
    return ("shuffle_image" in c
            and all(c.get(k) == v for k, v in PROTO.items()))


def main() -> int:
    # 前置：补丁是否已应用（否则 --shuffle-image 会直接被 argparse 拒掉）
    with open(SCRIPT, encoding="utf-8") as f:
        src = f.read()
    if "--shuffle-image" not in src or '"shuffle_image"' not in src:
        print("[FAIL] train_trajectory.py 尚未应用 --shuffle-image 补丁。")
        print("       先跑：python -W ignore code\\_add_shuffle_image.py")
        return 2

    jobs = build_jobs()
    log("=" * 100)
    log(f"第一梯队 B 驱动启动 {time.strftime('%Y-%m-%d %H:%M:%S')}　清单 {len(jobs)} 次")
    log(f"  图像侧打乱：noise={NOISE} × seeds {SEEDS}（与既有 noise70 逐种子配对）")
    log("=" * 100)

    todo = []
    for nz, sd, tag in jobs:
        p = os.path.join(RESULT_DIR, f"trajectory_{tag}.json")
        if valid(p):
            log(f"[skip] {tag}（已完成）")
        else:
            todo.append((nz, sd, tag))
    log(f"待跑 {len(todo)} 次")
    if not todo:
        return 0

    ok = fail = 0
    t_all = time.time()
    for i, (nz, sd, tag) in enumerate(todo, 1):
        log(f"\n---- [{i}/{len(todo)}] {tag}　noise={nz} seed={sd}　开始 "
            f"（已用时 {(time.time() - t_all) / 60:.1f} min）----")
        t0 = time.time()
        rlog = os.path.join(RESULT_DIR, f"_tier1_run_{tag}.log")
        cmd = [sys.executable, "-W", "ignore", SCRIPT,
               "--noise", str(nz), "--seed", str(sd), "--tag", tag,
               "--shuffle-image", *PROTO_ARGS]
        log("     " + " ".join(cmd[2:]))
        try:
            with open(rlog, "w", encoding="utf-8") as fh:
                p = subprocess.run(cmd, cwd=ROOT, stdout=fh,
                                   stderr=subprocess.STDOUT, timeout=3600)
            dt = time.time() - t0
            good = p.returncode == 0 and valid(
                os.path.join(RESULT_DIR, f"trajectory_{tag}.json"))
            if good:
                ok += 1
                log(f"[done] {tag}　用时 {dt / 60:.1f} min　rc=0")
            else:
                fail += 1
                log(f"[FAIL] {tag}　用时 {dt / 60:.1f} min　rc={p.returncode}"
                    f"　详见 {os.path.basename(rlog)}")
                try:
                    with open(rlog, encoding="utf-8", errors="ignore") as fh:
                        tail = "".join(fh.readlines()[-6:])
                    log("     " + tail.replace("\n", "\n     ")[:900])
                except Exception:
                    pass
        except subprocess.TimeoutExpired:
            fail += 1
            log(f"[FAIL] {tag}　超时 60 min 被杀")

    log("\n" + "=" * 100)
    missing = [t for _, _, t in jobs
               if not valid(os.path.join(RESULT_DIR, f"trajectory_{t}.json"))]
    log(f"收尾核对：清单 {len(jobs)} 次　成功 {ok}　失败 {fail}　缺失 {len(missing)}")
    log("  缺失清单：" + (", ".join(missing) if missing else "无 ✅"))
    log(f"总用时 {(time.time() - t_all) / 60:.1f} min")
    log("=" * 100)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
