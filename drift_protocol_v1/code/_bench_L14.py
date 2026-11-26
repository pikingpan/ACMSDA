"""_bench_L14.py —— L/14 成本分解（结果实时落盘，防中断丢输出）。

测三件事:
1. CPU 预处理单张耗时（是否瓶颈）;
2. 训练步耗时随 micro-batch / 是否缓存预处理张量的变化;
3. no_grad 快照吞吐随 batch 的变化（决定 n_anchor 与 snap_batch）。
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
LOG = os.path.join(ROOT, "results", "_bench_L14.txt")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


open(LOG, "w", encoding="utf-8").close()
import open_clip  # noqa: E402
import cub_data  # noqa: E402
from layerwise_drift import ensure_hf_endpoint  # noqa: E402
from train_trajectory import lora_parameters  # noqa: E402
from g6_localize_L import apply_lora_visual  # noqa: E402
from exp_m1 import pooled_layers  # noqa: E402
from layerwise_drift import CLIPExtractor  # noqa: E402

ensure_hf_endpoint(verbose=False)
dev = "cuda"
t_split = cub_data.find_manifest(os.path.join(ROOT, "data", "train_cub3000"))
imgs, txts, labs, _, _ = cub_data.load(
    os.path.join(ROOT, "data", "train_cub3000"), t_split)
log(f"训练集 {len(imgs)}")

t = time.time()
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="openai", device=dev)
tok = open_clip.get_tokenizer("ViT-L-14")
log(f"[load] 模型加载 {time.time()-t:.0f}s")

# --- 1) CPU 预处理 ---
t = time.time()
for i in range(48):
    preprocess(imgs[i])
cpu_t = time.time() - t
log(f"[CPU] 48 张预处理 = {cpu_t:.2f}s（{cpu_t/48*1000:.0f} ms/张）")

t = time.time()
N_CACHE = 512
cache = torch.stack([preprocess(im) for im in imgs[:N_CACHE]])
log(f"[CPU] 缓存 {N_CACHE} 张 = {time.time()-t:.1f}s  "
    f"{tuple(cache.shape)} {cache.nbytes/1e6:.0f}MB")

apply_lora_visual(model, layers=list(range(24)), r=8, alpha=16, verbose=False)
opt = torch.optim.AdamW(lora_parameters(model), lr=1e-4)
lps = lora_parameters(model)


def train_step(mb, accum, cached, nsteps=3):
    order = np.arange(N_CACHE)
    for b in range(nsteps):
        model.train()
        opt.zero_grad(set_to_none=True)
        for g in range(accum):
            sl = order[(b * accum + g) * mb:(b * accum + g + 1) * mb]
            if len(sl) < 4:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xi = (cache[sl] if cached else torch.stack(
                    [preprocess(imgs[int(i)]) for i in sl])).to(dev)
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


for mb, acc, ca in ((16, 3, False), (16, 3, True), (32, 1, True),
                    (48, 1, True), (64, 1, True)):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        train_step(mb, acc, ca, 1)                     # warmup
        t0 = time.time()
        train_step(mb, acc, ca, 3)
        dt = (time.time() - t0) / 3
        nim = mb * acc
        log(f"[step] micro={mb:>2} accum={acc} cached={int(ca)} ⇒ {dt:6.2f} s/step"
            f" ({nim} 图) = {nim/dt:5.1f} 图/s  峰值显存 "
            f"{torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    except RuntimeError as e:
        log(f"[step] micro={mb} accum={acc} cached={ca} ⇒ 失败 {str(e)[:70]}")
        torch.cuda.empty_cache()

# --- 3) no_grad 快照吞吐 ---
ex = CLIPExtractor(model_name="ViT-L-14", readout="raw", pool="token",
                   model=model, preprocess=preprocess, tokenizer=tok,
                   device=dev, detach=False, verbose=False)
model.eval()
for sb in (16, 32, 48):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad():
            V, T = pooled_layers(ex, model, preprocess, tok,
                                 imgs[:384], txts[:384], dev, batch_size=sb)
        dt = time.time() - t0
        log(f"[snap] batch={sb:>2} ⇒ {dt:5.1f}s / 384 图 = {dt/384*1000:5.0f} ms/图"
            f"  峰值显存 {torch.cuda.max_memory_allocated()/1e9:.2f}GB"
            f"  V{tuple(V.shape)}")
    except RuntimeError as e:
        log(f"[snap] batch={sb} ⇒ 失败 {str(e)[:70]}")
        torch.cuda.empty_cache()

log("DONE")
