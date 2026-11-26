"""
_run_tier1_CA.py —— 第一梯队实验 A + C 的**可断点续跑**驱动。

对应论文 v0.9 §9 Limitations 的两条：
  * (iii) 前半 —— noise-rate sweep：现在只有 70% 一个点 ⇒ 补 3 档，凑成 5 点剂量-响应；
  * (vi)       —— 质心移只 3 seeds（= notes/21 P1 #6）⇒ clean / noise70 各补 2 seeds 到 5 seeds。

设计（沿用 _sweep_L14.py 已验证的三条纪律）
------------------------------------------------
1. **幂等**：运行前先看 `results/trajectory_<tag>.json` 是否存在且含必要键，
   存在就跳过 ⇒ 中断后重启自动续跑；
2. **进程隔离**：每次运行一个全新子进程（本机物理内存 31.7 GB，同进程累积会 OOM）；
3. **每行进度立刻落盘**到 `results/_tier1_CA.log`，子进程输出另存
   `results/_tier1_run_<tag>.log`。

为什么 A 用**旧种子**、C 用**新种子**（这是刻意的设计，不是随手取的）
--------------------------------------------------------------------------
* A 要与已存在的 0.0 / 0.7 两档**逐种子配对**，所以必须复用 {20260926,20260927,20260928}
  这三个种子 ⇒ 5 档噪声曲线是**同一批种子**上的剂量-响应，任何跨档比较都是配对的；
* C 要**增加** clean / noise70 的种子数，所以必须用**没用过的新种子** {20260929,20260930}。
  若 C 也复用旧种子，就只是重复跑同样的东西，一个自由度都不增加。

A 与 C 的 tag 不同 ⇒ 即使种子集有交集也不会覆盖。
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
LOG = os.path.join(RESULT_DIR, "_tier1_CA.log")

NEED_KEYS = ("tag", "config", "trajectory")

# ---- 协议锚（**必须显式传给 train_trajectory.py**）--------------------------
# train_trajectory.py 的 argparse 默认值是 --epochs 20 --ckpt-every 40，
# 而论文 §6.3 与既有 6 次参考跑用的是 16 epochs / 48 步一个 checkpoint
# （= notes/10_漂移评测协议v1.md:361-362 的规范命令）。两者**不是同一个协议**。
#
# 2026-10-02 03:5x 发现：本驱动最初只传了 --noise/--seed/--tag，
# 于是静默地落到默认值 ⇒ A+C 的 13 次全是 20 epochs / 22 个 checkpoint，
# 与参考跑不同协议，同种子配对被"训练长度"污染。13 次全部作废重跑
# （错档文件已移到 results/_wrongproto/）。
#
# 现在的两道保险：
#   ① 命令行显式带上 PROTO_ARGS；
#   ② valid() 也查 config —— 协议不对的旧文件不会被 [skip] 掉，而是自动重跑。
PROTO = {"epochs": 16, "ckpt_every": 48}
PROTO_ARGS = ("--epochs", "16", "--ckpt-every", "48")

# ---- A：与既有 0.0/0.7 两档逐种子配对的噪声剂量-响应 ----
A_SEEDS = (20260926, 20260927, 20260928)
A_NOISES = (0.3, 0.5, 0.9)

# ---- C：把 clean / noise70 的种子数从 3 提到 5 ----
C_SEEDS = (20260929, 20260930)


def _tag(prefix: str, seed: int, first_seed: int) -> str:
    """首种子用裸 tag，其余带 _s<seed> 后缀 —— 与既有 6 个文件的命名约定一致。"""
    return prefix if seed == first_seed else f"{prefix}_s{seed}"


def build_jobs() -> list[tuple[float, int, str]]:
    jobs: list[tuple[float, int, str]] = []
    # A：噪声 0.3 / 0.5 / 0.9，各自首种子 20260926
    for nz in A_NOISES:
        prefix = f"noise{int(round(nz * 100))}"
        for sd in A_SEEDS:
            jobs.append((nz, sd, _tag(prefix, sd, A_SEEDS[0])))
    # C：clean 与 noise70 各补 2 个新种子
    for prefix, nz in (("clean", 0.0), ("noise70", 0.7)):
        for sd in C_SEEDS:
            jobs.append((nz, sd, f"{prefix}_s{sd}"))
    return jobs


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def valid(path: str) -> bool:
    """完成**且协议正确**才算数。

    只查"文件在不在"是不够的：2026-10-02 的 13 次跑文件全都完整，
    但 config 是 20 epochs / ckpt_every 40，与参考跑的 16/48 **不同协议**，
    同种子配对会被训练长度污染。协议不对 ⇒ 当没跑过，重跑。
    """
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return False
    if not (all(k in d for k in NEED_KEYS)
            and len(d.get("trajectory") or []) > 1):
        return False
    c = d.get("config") or {}
    return all(c.get(k) == v for k, v in PROTO.items())


def main() -> int:
    jobs = build_jobs()
    log("=" * 100)
    log(f"第一梯队 A+C 驱动启动 {time.strftime('%Y-%m-%d %H:%M:%S')}"
        f"　清单 {len(jobs)} 次")
    log(f"  A（noise sweep）：noise {A_NOISES} × seeds {A_SEEDS} = "
        f"{len(A_NOISES) * len(A_SEEDS)} 次　（与既有 0.0/0.7 逐种子配对）")
    log(f"  C（centroid 5 seeds）：clean/noise70 × seeds {C_SEEDS} = "
        f"{2 * len(C_SEEDS)} 次")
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
        log("无事可做。")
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
               *PROTO_ARGS]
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
                tail = ""
                try:
                    with open(rlog, encoding="utf-8", errors="ignore") as fh:
                        tail = "".join(fh.readlines()[-6:])
                except Exception:
                    pass
                log("     " + tail.replace("\n", "\n     ")[:900])
        except subprocess.TimeoutExpired:
            fail += 1
            log(f"[FAIL] {tag}　超时 60 min 被杀")

    # ---- 收尾核对：**必须核对运行次数**（本课题曾两次静默缺跑）----
    log("\n" + "=" * 100)
    missing = [t for _, _, t in jobs
               if not valid(os.path.join(RESULT_DIR, f"trajectory_{t}.json"))]
    log(f"收尾核对：清单 {len(jobs)} 次　本次成功 {ok}　失败 {fail}　"
        f"缺失 {len(missing)}")
    if missing:
        log("  缺失清单：" + ", ".join(missing))
    else:
        log("  清单内全部齐备 ✅")
    log(f"总用时 {(time.time() - t_all) / 60:.1f} min")
    log("=" * 100)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
