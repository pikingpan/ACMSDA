# -*- coding: utf-8 -*-
"""全参数微调（full fine-tuning）的**可行性探针**：只测显存峰值与每步耗时。

用途：`notes/21` §4 之外的一条 limitation 是「轨迹用 LoRA 而非全参微调，
动力学是否迁移未知」。要回答它必须先知道这台 8 GB 机器能不能跑全参微调。

本脚本**不写任何 results/**、**不训练到收敛**，只跑 N 步然后打印读数。
用法：
    python -W ignore code\\_smoke_fullft.py --bs 48
    python -W ignore code\\_smoke_fullft.py --bs 24 --steps 3
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import open_clip  # noqa: E402

import train_trajectory as T  # noqa: E402
from anchor_data import load as load_anchor  # noqa: E402
from layerwise_drift import ensure_hf_endpoint  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mode", choices=["full", "lora"], default="full")
    a = ap.parse_args()

    ensure_hf_endpoint(verbose=False)
    torch.manual_seed(20260926)
    np.random.seed(20260926)
    dev = "cuda"

    print("=" * 88)
    print(f"全参微调可行性探针　mode={a.mode}  bs={a.bs}  steps={a.steps}  lr={a.lr}")
    print("=" * 88)

    anchors, _ = load_anchor(T.ANCHOR_DIR)
    images, caps, _ = T.build_pairs(T.TRAIN_DIR, verbose=False)
    print(f"训练对 {len(images)}　锚点 {len(anchors)}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        T.MODEL_NAME, pretrained=T.PRETRAINED, device=dev)
    tok = open_clip.get_tokenizer(T.MODEL_NAME)

    if a.mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        T.apply_lora(model, r=8, alpha=16, verbose=False)
        params = T.lora_parameters(model) + [model.logit_scale]

    n_par = sum(p.numel() for p in params)
    print(f"可训练参数 {n_par:,}  ({n_par / 1e6:.1f} M)")

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(20260926)

    model.train()
    times = []
    for s in range(a.steps):
        idx = rng.integers(0, len(images), size=a.bs)
        imgs = [images[int(i)] for i in idx]
        txts = [caps[int(i)][0] for i in idx]
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            xi = torch.stack([preprocess(im) for im in imgs]).to(dev)
            ti = tok(txts).to(dev)
            fi = model.encode_image(xi).float()
            ft = model.encode_text(ti).float()
            fi = fi / fi.norm(dim=-1, keepdim=True)
            ft = ft / ft.norm(dim=-1, keepdim=True)
            lg = model.logit_scale.exp().clamp(max=100.0) * fi @ ft.t()
            lab = torch.arange(len(idx), device=dev)
            loss = 0.5 * (torch.nn.functional.cross_entropy(lg, lab)
                          + torch.nn.functional.cross_entropy(lg.t(), lab))
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        times.append(dt)
        peak = torch.cuda.max_memory_allocated() / 2**20
        resv = torch.cuda.max_memory_reserved() / 2**20
        print(f"  step {s + 1}/{a.steps}  loss {loss.item():.4f}  "
              f"{dt:.2f} s  peak_alloc {peak:.0f} MiB  peak_reserved {resv:.0f} MiB")

    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    peak = torch.cuda.max_memory_allocated() / 2**20
    resv = torch.cuda.max_memory_reserved() / 2**20
    steady = float(np.median(times[1:])) if len(times) > 1 else times[0]
    print("-" * 88)
    print(f"结果　bs={a.bs}  mode={a.mode}")
    print(f"  可训练参数        {n_par:,}")
    print(f"  峰值 allocated   {peak:.0f} MiB  ({peak / total:.0%} of {total:.0f} MiB)")
    print(f"  峰值 reserved    {resv:.0f} MiB  ({resv / total:.0%})")
    print(f"  稳态每步耗时     {steady:.2f} s")
    # 656 步 = 16 epochs x (2000 // bs) 的参考用时
    spp = max(1, 2000 // a.bs)
    print(f"  推算 16 epochs（{16 * spp} 步）≈ {16 * spp * steady / 60:.1f} min（不含锚点评估）")
    print(f"  判定：{'✅ 可跑' if resv < total * 0.92 else '❌ 显存过紧'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
