# -*- coding: utf-8 -*-
"""
_run_tier2_ext.py —— T2 功效扩展的驱动（D4 的执行）。

预注册见 `notes/29_T2功效扩展预注册.md`（判据写定于运行之前）。

与 `_run_tier2_NC.py` 的唯一差别：种子集 [[26,27,28]] -> [[29,30,31]]，
且只跑 `bicro` 臂 + 对照臂在 seed 20260931 上缺的那一次。

清单（4 次，串行）：
  1  nc_bicro_s20260929   seed=20260929  --nc-method bicro
  2  nc_bicro_s20260930   seed=20260930  --nc-method bicro
  3  nc_bicro_s20260931   seed=20260931  --nc-method bicro
  4  noise70_s20260931    seed=20260931  （vanilla，不带 --nc-method）

⚠️ 本驱动**不**碰 `results/_tier2_NC.log`，日志写 `results/_tier2_ext.log`。
⚠️ 协议键与 n=3 批次逐位相同；`noise70_s20260929/30` 已存在，直接复用为对照。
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
LOG = os.path.join(RESULT_DIR, "_tier2_ext.log")

NEED_KEYS = ("tag", "config", "trajectory")

PROTO = {"epochs": 16, "ckpt_every": 48}
PROTO_ARGS = ("--epochs", "16", "--ckpt-every", "48")
LR = 1e-4
NOISE = 0.7

# (tag, seed, nc_method)  nc_method=None ⇒ vanilla 臂
JOBS = [
    ("nc_bicro_s20260929", 20260929, "bicro"),
    ("nc_bicro_s20260930", 20260930, "bicro"),
    ("nc_bicro_s20260931", 20260931, "bicro"),
    ("noise70_s20260931", 20260931, None),
]

# 扩展所需的既有运行（必须已在盘上，否则整批中止）
REQUIRED_EXISTING = [
    ("trajectory_noise70.json", None),
    ("trajectory_noise70_s20260927.json", None),
    ("trajectory_noise70_s20260928.json", None),
    ("trajectory_noise70_s20260929.json", None),
    ("trajectory_noise70_s20260930.json", None),
    ("trajectory_nc_bicro.json", "bicro"),
    ("trajectory_nc_bicro_s20260927.json", "bicro"),
    ("trajectory_nc_bicro_s20260928.json", "bicro"),
]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def ok_proto(c, method):
    """完成、协议正确、且 nc_method 正确。"""
    if method is None:
        if c.get("nc_method") not in (None, ""):
            return False
    else:
        if c.get("nc_method") != method:
            return False
    return (not c.get("full_finetune")
            and not c.get("shuffle_image")
            and c.get("lora_r") == 8
            and abs(float(c.get("noise", -1.0)) - NOISE) < 1e-12
            and abs(float(c.get("lr", 0.0)) - LR) < 1e-12
            and all(c.get(k) == v for k, v in PROTO.items()))


def valid(path, method):
    if not os.path.exists(path):
        return False
    d = load(path)
    if not d:
        return False
    if not (all(k in d for k in NEED_KEYS) and len(d.get("trajectory") or []) > 1):
        return False
    return ok_proto(d.get("config") or {}, method)


def check_required():
    bad = []
    for fn, method in REQUIRED_EXISTING:
        p = os.path.join(RESULT_DIR, fn)
        if not valid(p, method):
            bad.append(fn)
    return bad


def main() -> int:
    if not os.path.exists(SCRIPT):
        print("[FAIL] 找不到 train_trajectory.py")
        return 2

    bad = check_required()
    if bad:
        print("[FAIL] 扩展所需的既有运行缺失或协议不符：")
        for b in bad:
            print("   -", b)
        return 2
    print("[ok] 8 个既有运行（对照 5 + bicro 3）协议核对通过")

    log("=" * 100)
    log(f"T2 功效扩展驱动启动 {time.strftime('%Y-%m-%d %H:%M:%S')}　清单 {len(JOBS)} 次")
    log(f"  预注册：notes/29_T2功效扩展预注册.md　目标 n = 6（种子 26..31）")
    log(f"  noise={NOISE}  lr={LR}  PROTO_ARGS={PROTO_ARGS}")
    log("=" * 100)

    todo = []
    for tag, sd, m in JOBS:
        p = os.path.join(RESULT_DIR, f"trajectory_{tag}.json")
        if valid(p, m):
            log(f"[skip] {tag}（已完成）")
        else:
            todo.append((tag, sd, m))
    log(f"待跑 {len(todo)} 次")
    if not todo:
        log("无待跑任务")
        return 0

    ok = fail = 0
    t_all = time.time()
    for i, (tag, sd, m) in enumerate(todo, 1):
        log(f"\n---- [{i}/{len(todo)}] {tag}  seed={sd}  nc_method={m}  开始 "
            f"（已用时 {(time.time() - t_all) / 60:.1f} min）----")
        t0 = time.time()
        rlog = os.path.join(RESULT_DIR, f"_tier2ext_run_{tag}.log")
        cmd = [sys.executable, "-W", "ignore", SCRIPT,
               "--noise", str(NOISE), "--seed", str(sd), "--tag", tag,
               "--lr", repr(LR), *PROTO_ARGS]
        if m:
            cmd += ["--nc-method", m]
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
    missing = [t for t, _, m in JOBS
               if not valid(os.path.join(RESULT_DIR, f"trajectory_{t}.json"), m)]
    log(f"收尾核对：清单 {len(JOBS)} 次　成功 {ok}　失败 {fail}　缺失 {len(missing)}")
    log("  缺失清单：" + (", ".join(missing) if missing else "无 ✅"))
    log(f"总用时 {(time.time() - t_all) / 60:.1f} min")
    log("=" * 100)

    # 扩展后应有 6 个配对种子
    for sd in (20260926, 20260927, 20260928, 20260929, 20260930, 20260931):
        suf = "" if sd == 20260926 else f"_s{sd}"
        v = os.path.exists(os.path.join(RESULT_DIR, f"trajectory_noise70{suf}.json"))
        b = os.path.exists(os.path.join(RESULT_DIR, f"trajectory_nc_bicro{suf}.json"))
        log(f"  seed {sd}: vanilla={'有' if v else '缺'}  bicro={'有' if b else '缺'}")
    log("=" * 100)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
