"""
train_data.py
=============
**微调轨迹实验**用的训练集（COCO Karpathy ``restval`` split）。

为什么单独一份
--------------
漂移度量的全部意义在于"锚点集固定不变"。若拿锚点集去训练，
测到的是**训练集上的拟合程度**，不是漂移。
本模块用的 ``restval`` 与锚点集（``test``）经核验**零重叠**，
代码里也做了硬断言。

与锚点集共享 ``anchor_data`` 的下载与校验设施，但**保留全部 5 条 caption**——
训练时 5 条 caption 都当作正样本，比只用第一条提供更密的监督。
"""

from __future__ import annotations

import json
import os
import time

from anchor_data import IMAGE_BASE, ImageList, download_images, verify   # noqa: F401

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)

PARQUET_URL = ("https://hf-mirror.com/datasets/yerevann/coco-karpathy/resolve/"
               "main/data/restval-00000-of-00001.parquet")

DEFAULT_SEED = 20260925
DEFAULT_N = 2000


def fetch_candidates(verbose: bool = True) -> list[dict]:
    """取回 restval 全部 30504 条，按 filename 字典序排列。"""
    import httpx
    import pyarrow.parquet as pq
    from anchor_data import _cache_dir

    local = os.path.join(_cache_dir(), "coco_karpathy_restval.parquet")
    if not os.path.exists(local):
        if verbose:
            print("[train] 下载 restval parquet …")
        with httpx.Client(follow_redirects=True, timeout=180.0) as c:
            r = c.get(PARQUET_URL)
            r.raise_for_status()
            with open(local, "wb") as f:
                f.write(r.content)
    rows = pq.read_table(local).to_pylist()
    for r in rows:
        r["sentences"] = [str(s).strip() for s in r["sentences"]]
    rows.sort(key=lambda r: r["filename"])
    if verbose:
        print(f"[train] restval 候选 {len(rows)} 条（每图 5 条 caption），已按字典序排序")
    return rows


def build(out_dir: str, n: int = DEFAULT_N, seed: int = DEFAULT_SEED,
          workers: int = 12, anchor_dir: str | None = None,
          verbose: bool = True) -> dict:
    import numpy as np

    rows_all = fetch_candidates(verbose=verbose)
    anchor_dir = anchor_dir or os.path.join(ROOT, "data", "anchor_coco1000")

    # 硬断言：训练集与锚点集必须零重叠，否则整个漂移实验无意义
    with open(os.path.join(anchor_dir, "anchor.json"), encoding="utf-8") as f:
        anchor_fns = {it["filename"] for it in json.load(f)["items"]}
    pool = [r for r in rows_all if r["filename"] not in anchor_fns]
    if len(pool) != len(rows_all):
        raise RuntimeError(f"restval 与锚点集有 "
                           f"{len(rows_all) - len(pool)} 张重叠，不应发生")
    if verbose:
        print(f"[train] 与锚点集重叠 0 张 ✔（锚点 {len(anchor_fns)} 张）")

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(pool), size=min(n, len(pool)), replace=False))
    chosen = [pool[int(i)] for i in idx]
    if verbose:
        print(f"[train] 抽出 {len(chosen)} 张：{chosen[0]['filename']} … "
              f"{chosen[-1]['filename']}")

    img_dir = os.path.join(out_dir, "images")
    if verbose:
        print(f"[train] 下载图像到 {img_dir} …")
    res = download_images(chosen, img_dir, workers=workers, verbose=verbose)
    ok = sum(1 for r in res if r["ok"])
    if verbose:
        tot = sum(r["bytes"] for r in res if r["ok"])
        print(f"[train] 成功 {ok}/{len(chosen)}，合计 {tot / 1024**2:.1f} MB")
        for i, r in enumerate(res):
            if not r["ok"]:
                print(f"    **失败** {chosen[i]['filename']}  {r.get('error')}")

    items = [{
        "filename": chosen[i]["filename"],
        "cocoid": chosen[i]["cocoid"],
        "captions": chosen[i]["sentences"],
        "bytes": res[i]["bytes"], "sha256": res[i]["sha256"],
    } for i in range(len(chosen))]

    manifest = {
        "name": f"coco-karpathy-restval-{len(chosen)}",
        "dataset": "yerevann/coco-karpathy", "split": "restval",
        "image_base": IMAGE_BASE, "seed": int(seed), "n": len(chosen), "n_ok": ok,
        "n_captions_per_image": len(chosen[0]["sentences"]),
        "selection_rule": "剔除锚点集 filename 后按字典序排序；"
                          "default_rng(seed).choice 无放回；下标升序",
        "disjoint_from_anchor": anchor_dir,
        "anchor_overlap": 0,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "items": items,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "train.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    if verbose:
        print(f"[train] manifest 写入 {os.path.join(out_dir, 'train.json')}")
    return manifest


def load(out_dir: str, only_ok: bool = True):
    """返回 ``(ImageList, list[list[str]], manifest)``——第二个是每图的 5 条 caption。"""
    with open(os.path.join(out_dir, "train.json"), encoding="utf-8") as f:
        man = json.load(f)
    img_dir = os.path.join(out_dir, "images")
    paths, caps = [], []
    for it in man["items"]:
        p = os.path.join(img_dir, it["filename"])
        if only_ok and (not os.path.exists(p) or os.path.getsize(p) == 0):
            continue
        paths.append(p)
        caps.append(it["captions"])
    return ImageList(paths), caps, man


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="构建微调用的 COCO restval 训练集")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "train_coco2000"))
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    build(a.out, n=a.n, seed=a.seed, workers=a.workers)
