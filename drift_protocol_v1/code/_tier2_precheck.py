# -*- coding: utf-8 -*-
"""T2 驱动程序预检：只核对清单与对照臂，不启动训练。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _run_tier2_NC as t2  # noqa: E402

bad = t2.check_vanilla()
print("对照臂协议核对：", "全部通过 ✅" if not bad else f"不符 {bad} ❌")
jobs = t2.build_jobs()
print(f"清单 {len(jobs)} 次：")
for m, sd, tag in jobs:
    p = os.path.join(t2.RESULT_DIR, f"trajectory_{tag}.json")
    print(f"  {tag:24s} method={m:6s} seed={sd}  已存在={os.path.exists(p)}")

src = open(t2.SCRIPT, encoding="utf-8").read()
print("--nc-method in train_trajectory.py:", "--nc-method" in src)
print("nc_loss defined:", "def nc_loss" in src)
