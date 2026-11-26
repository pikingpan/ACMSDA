"""_bench3_L14.py —— 只要一个数：训练步吞吐随 micro-batch 的变化（无缓存版）。

前两版失败原因已定位：**host 内存耗尽**（物理内存仅 31.7 GB），
不是会话中断。所以本版:
* **不建预处理缓存**（CPU 预处理仅 13 ms/图，缓存收益小、占 308 MB）;
* 失败用 `continue` 而不是 `break`，一个配置失败不影响其余;
* 每步前后记录可用提交内存，便于判断余量。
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
LOG = os.path.join(ROOT, "results", "_bench3_L14.txt")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def mem():
    import ctypes

    class M(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("mL", ctypes.c_ulong),
                    ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                    ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                    ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                    ("ae", ctypes.c_ulonglong)]
    m = M()
    m.l = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ap / 1e9, m.av / 1e9


open(LOG, "w", encoding="utf-8").close()
import open_clip  # noqa: E402
import cub_data  # noqa: E402
from layerwise_drift import ensure_hf_endpoint  # noqa: E402
from train_trajectory import lora_parameters  # noqa: E402
from g6_localize_L import apply_lora_visual  # noqa: E402

ensure_hf_endpoint(verbose=False)
dev = "cuda"
phys, commit = mem()
log(f"起始：物理可用 {phys:.1f} GB　提交可用 {commit:.1f} GB")
t_split = cub_data.find_manifest(os.path.join(ROOT, "data", "train_cub3000"))
imgs, txts, labs, _, _ = cub_data.load(
    os.path.join(ROOT, "data", "train_cub3000"), t_split)
phys, commit = mem()
log(f"训练数据载入后：物理可用 {phys:.1f} GB　提交可用 {commit:.1f} GB")
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="openai", device=dev)
tok = open_clip.get_tokenizer("ViT-L-14")
apply_lora_visual(model, layers=list(range(24)), r=8, alpha=16, verbose=False)
opt = torch.optim.AdamW(lora_parameters(model), lr=1e-4)
lps = lora_parameters(model)
phys, commit = mem()
log(f"模型载入后：物理可用 {phys:.1f} GB　提交可用 {commit:.1f} GB")


def step(mb, accum, nsteps):
    order = np.arange(len(imgs))
    for b in range(nsteps):
        model.train()
        opt.zero_grad(set_to_none=True)
        for g in range(accum):
            sl = order[(b * accum + g) * mb:(b * accum + g + 1) * mb]
            if len(sl) < 4:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xi = torch.stack([preprocess(imgs[int(i)]) for i in sl]).to(dev)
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


for mb, acc in ((16, 3), (32, 1), (32, 2), (48, 1), (64, 1)):
    log(f"CONFIG micro={mb} accum={acc} …")
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        step(mb, acc, 1)
        torch.cuda.synchronize()
        t0 = time.time()
        step(mb, acc, 2)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 2
        nim = mb * acc
        phys, commit = mem()
        log(f"[step] micro={mb:>2}×accum={acc} ⇒ {dt:6.2f} s/optim-step"
            f"（{nim} 图）= {nim/dt:5.1f} 图/s　"
            f"⇒ 100 步 ≈ {dt*100/60:5.1f} min　"
            f"显存峰值 {torch.cuda.max_memory_allocated()/1e9:.2f} GB　"
            f"提交可用 {commit:.1f} GB")
    except Exception as e:
        log(f"[step] micro={mb} accum={acc} ⇒ 失败 {type(e).__name__} "
            f"{str(e)[:110]}")
        torch.cuda.empty_cache()
log("DONE")
