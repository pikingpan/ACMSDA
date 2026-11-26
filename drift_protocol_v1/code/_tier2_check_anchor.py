# -*- coding: utf-8 -*-
"""核对既有 LoRA noise70 臂的 anchor/train/protocol 是否与驱动默认值一致。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = ("noise70", "noise70_s20260927", "noise70_s20260928",
        "noise70_s20260929", "noise70_s20260930")

keys = ("model", "pretrained", "epochs", "batch_size", "lr", "ckpt_every",
        "noise", "seed", "lora_r", "lora_alpha", "cca_k", "cca_ridge",
        "n_fit", "n_eval", "thr", "shuffle_image", "full_finetune")

for t in TAGS:
    p = os.path.join(ROOT, "results", f"trajectory_{t}.json")
    d = json.load(open(p, encoding="utf-8"))
    c = d["config"]
    print(f"\n=== {t}")
    print("  config :", {k: c.get(k) for k in keys})
    print("  anchor :", d["anchor"])
    print("  train  :", d["train"])
