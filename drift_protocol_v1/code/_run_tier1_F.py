"""
_run_tier1_F.py —— 第一梯队实验 F：**全参数微调轨迹**（full fine-tuning），可断点续跑。

对应论文 v0.9 §9 (ii)：
    "Trajectories use LoRA rather than full fine-tuning; whether the dynamics
     transfer is open."
本驱动就是去关掉这个 limitation。

设计
----
**只改一件事**：把 LoRA r=8/alpha=16 换成"两个塔 + logit_scale 全部可训练"。
其余一切（锚点集、训练集、split seed、batch 48、16 epochs、ckpt-every 48、
cca_k=64、ridge=10、noise 注入的 RNG 顺序）与既有 LoRA 跑法**逐位相同**，
tag 前缀 `fullft_`，与前缀为 `noise*`/`imgn70*` 的 LoRA 跑互不覆盖。

条件：clean(noise=0.0) 与 文本侧打乱 70%(noise=0.7)，各 3 个种子
{20260926, 20260927, 20260928} ⇒ **6 次**。这 3 个种子与既有 LoRA 的
noise70 三条曲线、以及 5 个 clean 种子中的 3 个**同种子**，因此
"LoRA 版 − 全参版"是干净的同种子配对差。

学习率的选择（**写在数据到达之前**）
------------------------------------
LoRA 跑法用 `--lr 1e-4`。全参微调在**同一个 lr 下不稳定**：
`code/_smoke_fullft.py`（可行性探针，只跑 6 步、不写 results/）实测
    lr=1e-4：loss 0.227 → 1.709 → 1.662 → 3.213 → 2.797 → 2.776（发散）
    lr=3e-5：loss 0.227 → 0.360 → 0.651 → 0.471 → 0.626 → 0.499（平稳）
    lr=1e-5：loss 0.227 → 0.383 → 0.485 → 0.400 → 0.450 → 0.142（平稳）
⇒ **主臂取 lr=1e-5**，选它的依据是**损失稳定性**（仪器有效性），
不是任何漂移读数。旁证：显存峰值 reserved 4224 MiB / 8188 MiB（52%），
稳态 0.36 s/step ⇒ 656 步 ≈ 3.9 min（+锚点评估约 8 min ≈ 12 min/次）。

判据（预注册，写在 `notes/23` §9.5）
------------------------------------
P4a 两形态对比复现、P4b 深度结构符号翻转、P4c 间距为正。
全部是**方向/布尔判据**，不含"用小样本估的 SD 当分母的硬阈值"
（遵守 `notes/10` §13 规则 R6）。

前置条件：`train_trajectory.py` 必须已含 `--full-finetune`。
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
LOG = os.path.join(RESULT_DIR, "_tier1_F.log")

NEED_KEYS = ("tag", "config", "trajectory")

# ---- 协议锚（**必须显式传给 train_trajectory.py**）--------------------------
# 同 _run_tier1_CA.py / _run_tier1_B.py：默认值是 --epochs 20 --ckpt-every 40，
# 只有显式传 16/48 才与论文 §6.3 的 22 次既有跑可配对。
PROTO = {"epochs": 16, "ckpt_every": 48}
PROTO_ARGS = ("--epochs", "16", "--ckpt-every", "48")

LR = 1e-5
SEEDS = (20260926, 20260927, 20260928)
CONDITIONS = ((0.0, "fullft_c"), (0.7, "fullft_n70"))


def build_jobs() -> list[tuple[float, int, str]]:
    jobs = []
    for nz, base in CONDITIONS:
        for sd in SEEDS:
            tag = base if sd == SEEDS[0] else f"{base}_s{sd}"
            jobs.append((nz, sd, tag))
    return jobs


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def valid(path: str) -> bool:
    """完成、是**全参微调**、**且协议正确**才算数。"""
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
    return (c.get("full_finetune") is True
            and c.get("lora_r") == 0
            and abs(float(c.get("lr", 0.0)) - LR) < 1e-12
            and all(c.get(k) == v for k, v in PROTO.items()))


def main() -> int:
    with open(SCRIPT, encoding="utf-8") as f:
        src = f.read()
    if "--full-finetune" not in src or '"full_finetune"' not in src:
        print("[FAIL] train_trajectory.py 尚未支持 --full-finetune。")
        return 2

    jobs = build_jobs()
    log("=" * 100)
    log(f"第一梯队 F 驱动启动 {time.strftime('%Y-%m-%d %H:%M:%S')}　清单 {len(jobs)} 次")
    log(f"  全参数微调：重跑 {sorted({nz for nz, _, _ in jobs})} 档噪声 × seeds {SEEDS}")
    log(f"  lr={LR}（由损失稳定性探针选定，见本文件头）　PROTO_ARGS={PROTO_ARGS}")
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
               "--full-finetune", "--lr", repr(LR), *PROTO_ARGS]
        log("     " + " ".join(cmd[2:]))
        try:
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            with open(rlog, "w", encoding="utf-8") as fh:
                p = subprocess.run(cmd, cwd=ROOT, stdout=fh,
                                   stderr=subprocess.STDOUT, timeout=3600,
                                   env=env)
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
