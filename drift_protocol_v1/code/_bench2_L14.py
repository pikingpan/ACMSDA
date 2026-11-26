"""_bench2_L14.py —— 只测一件事：训练步吞吐随 micro-batch 的变化。

上一版基准被会话中断杀掉（CUDA 上下文丢失），所以本版：
* 每个配置**先写日志再跑**，部分结果必定落盘;
* 测完立刻 flush;
* 不测快照（另开一次），把总时长压到 3 分钟量级。

已知：CPU 预处理 13 ms/图 ⇒ 48 图仅 0.62 s，**不是瓶颈**；瓶颈在 GPU。
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
ROOT = os.path.dirname(_HERE)
LOG = os.path.join(ROOT, "results", "_bench2_L14.txt")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


open(LOG, "w", encoding="utf-8").close()
import open_clip  # noqa: E402
import cub_data  # noqa: E402
from layerwise_drift import ensure_hf_endpoint, CLIPExtractor  # noqa: E402
from train_trajectory import lora_parameters  # noqa: E402
from g6_localize_L import apply_lora_visual  # noqa: E402
from exp_m1 import pooled_layers  # noqa: E402

ensure_hf_endpoint(verbose=False)
dev = "cuda"
log(f"torch {torch.__version__}  GPU {torch.cuda.get_device_name(0)}")
t_split = cub_data.find_manifest(os.path.join(ROOT, "data", "train_cub3000"))
imgs, txts, labs, _, _ = cub_data.load(
    os.path.join(ROOT, "data", "train_cub3000"), t_split)
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="openai", device=dev)
tok = open_clip.get_tokenizer("ViT-L-14")
apply_lora_visual(model, layers=list(range(24)), r=8, alpha=16, verbose=False)
opt = torch.optim.AdamW(lora_parameters(model), lr=1e-4)
lps = lora_parameters(model)
N_CACHE = 512
cache = torch.stack([preprocess(im) for im in imgs[:N_CACHE]])
log(f"缓存 {N_CACHE} 张就绪")


def step(mb, accum, nsteps=2):
    order = np.arange(N_CACHE)
    for b in range(nsteps):
        model.train()
        opt.zero_grad(set_to_none=True)
        for g in range(accum):
            sl = order[(b * accum + g) * mb:(b * accum + g + 1) * mb]
            if len(sl) < 4:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xi = cache[sl].to(dev)
                tk = tok([txts[int(i)] for i in sl]).to(dev)
                fi = model.encode_image(xi).float()
                ft = model.encode_text(tk).float()
                fi = fi / fi.norm(dim=-1, keepdim=True)
                ft = ft / ft.norm(dim=-1, keepdim=True)
                lg = model.logit_scale.exp().clamp(max=100.0) * fi @ ft.t()
                lab = torch.arange(len(sl), device=dev)
                loss = 0.5 * (torch.nn.functional.cross_entropy(lg, lab)
                              + torch.nn.functional.cross_entropy(lg.t(), lab))
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(lps, 1.0)
        opt.step()


for mb, acc in ((16, 3), (32, 1), (48, 1), (64, 1), (96, 1)):
    log(f"CONFIG micro={mb} accum={acc} 开始…")
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        step(mb, acc, 1)
        t0 = time.time()
        step(mb, acc, 2)
        dt = (time.time() - t0) / 2
        log(f"[step] micro={mb:>2} accum={acc} ⇒ {dt:6.2f} s/step ({mb*acc} 图)"
            f" = {mb*acc/dt:5.1f} 图/s　峰值显存 "
            f"{torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    except RuntimeError as e:
        log(f"[step] micro={mb:>2} accum={acc} ⇒ 失败 {str(e)[:90]}")
        torch.cuda.empty_cache()
        break

# 快照吞吐（独立、便宜）
ex = CLIPExtractor(model_name="ViT-L-14", readout="raw", pool="token",
                   model=model, preprocess=preprocess, tokenizer=tok,
                   device=dev, detach=False, verbose=False)
model.eval()
for sb in (32, 64):
    log(f"SNAP batch={sb} 开始…")
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad():
            V, T = pooled_layers(ex, model, preprocess, tok,
                                 imgs[:256], txts[:256], dev, batch_size=sb)
        dt = time.time() - t0
        log(f"[snap] batch={sb:>2} ⇒ {dt:5.1f}s/256 图 = {dt/256*1000:5.0f} ms/图"
            f"（{256/dt:5.1f} 图/s）　峰值显存 "
            f"{torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    except RuntimeError as e:
        log(f"[snap] batch={sb} ⇒ 失败 {str(e)[:90]}")
        torch.cuda.empty_cache()
log("DONE")
