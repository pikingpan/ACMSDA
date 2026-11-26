"""
demo_layer_alignment.py
=======================
验证：正则化 CCA 能否让**中间层**的跨模态对齐变成良定义量？

对比两种读法
------------
* ``head``  —— 每层过模型最终读出头（`layerwise_drift.py` 的默认做法）
  实测：ViT-B-32 上 0–10 层零样本准确率全为 0，仅末层有效 → 层定位退化。
* ``raw + CCA`` —— 每层原始特征，用**在参考集上拟合的** CCA 基投到共享空间。

若后者能在中间层给出非平凡的准确率，则创新点 3（层定位）的地基就稳了。

锚点集：程序生成的"颜色 × 形状"合成图文对（无需下载数据集）。
"""

from __future__ import annotations

import numpy as np

from layer_alignment import (
    LinearCCA,
    cca_canonical_correlation_mean,
    zeroshot_accuracy,
)

COLORS = {
    "red": (220, 30, 30), "green": (30, 170, 60), "blue": (40, 80, 220),
    "yellow": (240, 210, 30), "cyan": (30, 190, 200), "magenta": (210, 40, 180),
    "orange": (240, 130, 30), "purple": (120, 60, 190),
}
SHAPES = ["circle", "square", "triangle", "star", "cross"]


def make_anchor_images(per_class: int = 10, seed: int = 0, size: int = 224):
    """生成"颜色 × 形状"合成图与对应文本。返回 (images, texts, labels, text_labels)。"""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    classes = [(c, s) for c in COLORS for s in SHAPES]
    images, texts, labels = [], [], []
    for ci, (cname, sname) in enumerate(classes):
        texts.append(f"a photo of a {cname} {sname}")
        for _ in range(per_class):
            im = Image.new("RGB", (size, size), (255, 255, 255))
            d = ImageDraw.Draw(im)
            cx = size / 2 + rng.normal(scale=8)
            cy = size / 2 + rng.normal(scale=8)
            r = size * 0.26 * (1 + 0.15 * rng.normal())
            col = COLORS[cname]
            if sname == "circle":
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
            elif sname == "square":
                d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=col)
            elif sname == "triangle":
                d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=col)
            elif sname == "cross":
                w = r * 0.45
                d.rectangle([cx - w, cy - r, cx + w, cy + r], fill=col)
                d.rectangle([cx - r, cy - w, cx + r, cy + w], fill=col)
            else:  # star（用五角星多边形近似）
                pts = []
                for i in range(10):
                    ang = -np.pi / 2 + i * np.pi / 5
                    rad = r if i % 2 == 0 else r * 0.45
                    pts.append((cx + rad * np.cos(ang), cy + rad * np.sin(ang)))
                d.polygon(pts, fill=col)
            images.append(im)
            labels.append(ci)
    return images, texts, np.array(labels), np.arange(len(classes))


def main(n_fit: int = 200, n_eval: int = 200, k: int = 64,
         ridge: float = 1.0, pool: str = "token"):
    from layerwise_drift import AnchorSet, CLIPExtractor

    print("=" * 78)
    print("逐层跨模态对齐：head 读出头  vs  raw + CCA")
    print("=" * 78)
    images, texts, img_labels, txt_labels = make_anchor_images()
    n_txt = len(texts)
    print(f"合成锚点集：{len(images)} 张图，{n_txt} 条文本（{len(COLORS)} 色 × {len(SHAPES)} 形）")
    print(f"零样本随机水平 = 1/{n_txt} = {1 / n_txt:.4f}\n")

    anchors = AnchorSet(images, texts, meta={"source": "synthetic_shapes", "seed": 0})

    # ---------- 读法一：最终读出头 ----------
    ex_head = CLIPExtractor(model_name="ViT-B-32", readout="head", pool=pool)
    snap_head = ex_head.snapshot(anchors)
    L = len(snap_head)
    acc_head = [
        zeroshot_accuracy(*snap_head[l], img_labels, txt_labels) for l in range(L)
    ]

    # ---------- 读法二：原始特征 + CCA ----------
    ex_raw = CLIPExtractor(model_name="ViT-B-32", readout="raw", pool=pool)
    snap_raw = ex_raw.snapshot(anchors)

    # 按图像划分拟合/评估集（同一批图同时用于两塔，保持配对）
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(images))
    fit_idx, ev_idx = perm[:n_fit], perm[n_fit:n_fit + n_eval]

    acc_cca, rho_cca = [], []
    for l in range(L):
        X, Y = snap_raw[l]
        # CCA 需要配对观测：把类别文本按图像的类别展开到每张图。
        # 展开后的均值与 40 条唯一文本的均值相同（每类等量），
        # 故后续用同一 mean_y 变换唯一文本是一致的。
        Ypair = Y[img_labels]
        cca = LinearCCA(n_components=k, ridge=ridge).fit(X[fit_idx], Ypair[fit_idx])
        Xf = cca.transform(X=X[ev_idx])
        Yf = cca.transform(Y=Y)                       # 40 条唯一文本
        acc_cca.append(zeroshot_accuracy(Xf, Yf, img_labels[ev_idx], txt_labels))
        rho_cca.append(cca_canonical_correlation_mean(cca, top=8))

    print(f"{'层':>4}{'head 准确率':>14}{'CCA 准确率':>13}{'前8典型相关':>14}{'视觉维':>9}{'文本维':>9}")
    print("-" * 66)
    for l in range(L):
        print(f"{l:>4}{acc_head[l]:>14.3f}{acc_cca[l]:>13.3f}"
              f"{rho_cca[l]:>14.3f}{snap_raw[l][0].shape[-1]:>9}{snap_raw[l][1].shape[-1]:>9}")
    print("-" * 66)

    nz_head = int(np.sum(np.array(acc_head) > 0.05))
    nz_cca = int(np.sum(np.array(acc_cca) > 0.05))
    print(f"\n准确率 > 0.05 的层数：  head {nz_head}/{L}   CCA {nz_cca}/{L}")
    print(f"平均准确率：            head {np.mean(acc_head):.3f}   "
          f"CCA {np.mean(acc_cca):.3f}")
    print(f"末层准确率：            head {acc_head[-1]:.3f}   CCA {acc_cca[-1]:.3f}")

    print("\n结论：")
    if nz_cca > nz_head:
        print(f"  ✅ CCA 使中间层的对齐变为**良定义**：有效层数由 {nz_head} 增至 {nz_cca}。")
        print("     → 创新点 3（层定位）可以建立在 CCA 投影后的剖面上，地基稳。")
    else:
        print("  ❌ CCA 未能恢复中间层的对齐，需检查正则强度或换用非线性探针。")
    print(f"  前 8 个典型相关系数在末层为 {rho_cca[-1]:.3f}，中间层见上表——")
    print("  该量是「线性共享结构强度」的规范不变刻画，可作为层定位的第二个信号。")

    ex_head.close()
    ex_raw.close()
    return acc_head, acc_cca, rho_cca


if __name__ == "__main__":
    main()
