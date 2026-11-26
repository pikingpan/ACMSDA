# -*- coding: utf-8 -*-
"""核对 noise70 对照臂实际用的 anchor / train 目录，修正 notes/27 的笔误。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for tag in ("noise70", "clean", "nc_ncr"):
    p = os.path.join(ROOT, "results", f"trajectory_{tag}.json")
    if not os.path.exists(p):
        print(f"{tag:10s} (无文件)")
        continue
    d = json.load(open(p, encoding="utf-8"))
    c = d.get("config", {})
    a = d.get("anchor", {})
    print(f"{tag:10s} anchor_dir={c.get('anchor_dir')!r} "
          f"train_dir={c.get('train_dir')!r}")
    print(f"{'':10s} anchor.meta={ {k: a[k] for k in list(a)[:6]} }")
