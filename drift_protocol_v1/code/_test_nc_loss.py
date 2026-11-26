# -*- coding: utf-8 -*-
"""T2 冒烟测试：nc_loss 三条分支的形状/有限性/梯度 + 空方法逐位等价。"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_trajectory import nc_loss, NC_METHODS  # noqa: E402


def main():
    torch.manual_seed(0)
    B = 48
    lg = torch.randn(B, B, dtype=torch.float32) * 3.0

    lab = torch.arange(B)
    ref = 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.t(), lab))

    loss0, info0 = nc_loss(lg, "", 0.7)
    print("empty  bitwise-equal:", bool(loss0 == ref), " info:", info0)
    assert loss0 == ref, "空方法必须与历史跑法逐位一致"

    for m in ("ncr", "bicro"):
        x = lg.clone().requires_grad_(True)
        loss, info = nc_loss(x, m, 0.7)
        loss.backward()
        print(f"{m:6s} loss={float(loss):.6f} finite={bool(torch.isfinite(loss))} "
              f"grad_nonzero={int((x.grad != 0).sum())}/{B*B} info={info}")
        assert torch.isfinite(loss), m
        assert torch.isfinite(x.grad).all(), m
        assert (x.grad != 0).any(), m

    # NCR 的选择器：干净比例应当接近 1-noise
    _, info = nc_loss(lg, "ncr", 0.7)
    print("ncr clean_frac (期望≈0.30):", round(info["clean_frac"], 4))

    # 极端情形：B=1
    one = torch.randn(1, 1)
    for m in ("ncr", "bicro", ""):
        lo, _ = nc_loss(one, m, 0.7)
        print(f"B=1 {m or 'empty':6s} -> {float(lo):.6f} finite={bool(torch.isfinite(lo))}")
        assert torch.isfinite(lo)

    # 非法方法名
    try:
        nc_loss(lg, "nope", 0.7)
    except ValueError as e:
        print("unknown method raises ValueError:", e)
    else:
        raise AssertionError("应当抛 ValueError")

    print("\nOK  NC_METHODS =", NC_METHODS)


if __name__ == "__main__":
    main()
