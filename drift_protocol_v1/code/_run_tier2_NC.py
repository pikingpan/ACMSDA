"""
_run_tier2_NC.py —— 第二梯队实验 T2：**两个 noisy-correspondence 基线的漂移剖面**。

用户 m07029 批准：「跑 T2（NC 基线对比，6 次运行 ≈ 72 min）」。
预注册判据写在 `notes/27_T2_NC基线对比预注册.md`（**先写判据、后跑**）。

设计
----
**只改一件事**：把对称 InfoNCE 换成 NCR / BiCro 的单模型还原损失
（`train_trajectory.nc_loss`，实现见该函数 docstring）。其余一切
（锚点集、训练集、split seed、batch 48、16 epochs、ckpt-every 48、
lr 1e-4、LoRA r=8/alpha=16、noise 注入的 RNG 顺序、CCA ridge=10 k=64）
与既有 LoRA `noise70` 臂**逐位相同**。

条件：noise=0.7（文本侧打乱），nc_method ∈ {ncr, bicro}，
种子 {20260926, 20260927, 20260928} ⇒ **6 次**。
tag：`nc_ncr`/`nc_ncr_s<seed>`、`nc_bicro`/`nc_bicro_s<seed>`
（与前缀 `noise*`/`imgn70*`/`fullft_*` 互不覆盖）。

对照臂：现成的 `results/trajectory_noise70{,_s20260927,_s20260928}.json`
（同种子、同噪声、同协议、同为 LoRA）⇒ 「baseline − vanilla」是干净的同种子配对差。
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
LOG = os.path.join(RESULT_DIR, "_tier2_NC.log")

NEED_KEYS = ("tag", "config", "trajectory")

# ---- 协议锚（与既有 LoRA noise70 臂完全一致）-------------------------------
PROTO = {"epochs": 16, "ckpt_every": 48}
PROTO_ARGS = ("--epochs", "16", "--ckpt-every", "48")

LR = 1e-4
NOISE = 0.7
SEEDS = (20260926, 20260927, 20260928)
METHODS = ("ncr", "bicro")
VANILLA_TAGS = ("noise70", "noise70_s20260927", "noise70_s20260928")


def build_jobs() -> list[tuple[str, int, str]]:
    jobs = []
    for m in METHODS:
        for sd in SEEDS:
            base = f"nc_{m}"
            tag = base if sd == SEEDS[0] else f"{base}_s{sd}"
            jobs.append((m, sd, tag))
    return jobs


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def valid(path: str, method: str) -> bool:
    """完成、**nc_method 正确**、**且协议正确**才算数。"""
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
    return (c.get("nc_method") == method
            and c.get("full_finetune") is False
            and c.get("lora_r") == 8
            and c.get("shuffle_image") is False
            and abs(float(c.get("noise", -1.0)) - NOISE) < 1e-12
            and abs(float(c.get("lr", 0.0)) - LR) < 1e-12
            and all(c.get(k) == v for k, v in PROTO.items()))


def check_vanilla() -> list[str]:
    """对照臂是否都在、且协议对齐。"""
    bad = []
    for t in VANILLA_TAGS:
        p = os.path.join(RESULT_DIR, f"trajectory_{t}.json")
        try:
            with open(p, encoding="utf-8") as f:
                c = json.load(f)["config"]
        except Exception:
            bad.append(t)
            continue
        if not (abs(float(c.get("noise", -1.0)) - NOISE) < 1e-12
                and c.get("lora_r") == 8
                and not c.get("shuffle_image")
                and not c.get("full_finetune")
                and all(c.get(k) == v for k, v in PROTO.items())):
            bad.append(t)
    return bad


def main() -> int:
    with open(SCRIPT, encoding="utf-8") as f:
        src = f.read()
    if "--nc-method" not in src or "def nc_loss" not in src:
        print("[FAIL] train_trajectory.py 尚未支持 --nc-method / nc_loss。")
        return 2

    bad = check_vanilla()
    if bad:
        print(f"[FAIL] 对照臂缺失或协议不符：{bad}")
        return 2

    jobs = build_jobs()
    log("=" * 100)
    log(f"第二梯队 T2 驱动启动 {time.strftime('%Y-%m-%d %H:%M:%S')}　清单 {len(jobs)} 次")
    log(f"  NC 基线单模型还原：{METHODS}　noise={NOISE}　seeds={SEEDS}")
    log(f"  对照臂 {VANILLA_TAGS} 已核对通过（同种子同协议）")
    log(f"  lr={LR}　PROTO_ARGS={PROTO_ARGS}　预注册：notes/27")
    log("=" * 100)

    todo = []
    for m, sd, tag in jobs:
        p = os.path.join(RESULT_DIR, f"trajectory_{tag}.json")
        if valid(p, m):
            log(f"[skip] {tag}（已完成）")
        else:
            todo.append((m, sd, tag))
    log(f"待跑 {len(todo)} 次")
    if not todo:
        return 0

    ok = fail = 0
    t_all = time.time()
    for i, (m, sd, tag) in enumerate(todo, 1):
        log(f"\n---- [{i}/{len(todo)}] {tag}　nc_method={m} seed={sd}　开始 "
            f"（已用时 {(time.time() - t_all) / 60:.1f} min）----")
        t0 = time.time()
        rlog = os.path.join(RESULT_DIR, f"_tier2_run_{tag}.log")
        cmd = [sys.executable, "-W", "ignore", SCRIPT,
               "--noise", str(NOISE), "--seed", str(sd), "--tag", tag,
               "--nc-method", m, "--lr", repr(LR), *PROTO_ARGS]
        log("     " + " ".join(cmd[2:]))
        try:
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            with open(rlog, "w", encoding="utf-8") as fh:
                p = subprocess.run(cmd, cwd=ROOT, stdout=fh,
                                   stderr=subprocess.STDOUT, timeout=3600,
                                   env=env)
            dt = time.time() - t0
            good = p.returncode == 0 and valid(
                os.path.join(RESULT_DIR, f"trajectory_{tag}.json"), m)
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
    missing = [t for m, _, t in jobs
               if not valid(os.path.join(RESULT_DIR, f"trajectory_{t}.json"), m)]
    log(f"收尾核对：清单 {len(jobs)} 次　成功 {ok}　失败 {fail}　缺失 {len(missing)}")
    log("  缺失清单：" + (", ".join(missing) if missing else "无 ✅"))
    log(f"总用时 {(time.time() - t_all) / 60:.1f} min")
    log("=" * 100)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
