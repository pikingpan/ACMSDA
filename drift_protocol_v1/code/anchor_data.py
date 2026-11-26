"""
anchor_data.py
==============
**真实**跨模态锚点集的构建与加载。

为什么需要它
------------
漂移度量的一切结论都建立在"锚点集固定不变"之上。
合成数据（纯色图 + 模板文本）只能验证流水线通不通，
不能支撑任何关于真实模型对齐结构的结论——
真实图像有纹理、遮挡、多物体，真实 caption 有多子句、指代、语序变化，
这些恰恰是"跨模态耦合"漂移的主要来源。

语料选择
--------
**COCO val2014 / Karpathy test split**（5000 图，每图 5 条人工 caption）。

  * 是跨模态检索的标准评测集，结果可与已发表数字直接对照；
  * Karpathy split 的 caption 是官方 5 条人工标注，非机器生成；
  * 图像可从 ``images.cocodataset.org`` 逐张取，**不需要下载 6 GB 的整包**。

（Flickr30K 在 HF 上只有单个 4.19 GB 的 zip，虽然可用 HTTP Range 局部解压，
但工程复杂度高、收益相同，故不作首选。它可作为后续第二个锚点集做跨语料复核。）

可复现性契约
------------
1. 候选池按 ``filename`` **字典序**排序（filename 唯一），消除 parquet 行序依赖；
2. 用固定种子从候选池无放回抽 ``n`` 个下标，再**升序**排列；
3. 每图取 ``sentences[0]`` 作为 caption——**取法固定**，否则锚点不可复现；
4. 全部条目（filename + 5 条 caption + 图像 sha256）写入 ``anchor.json``，
   并计算内容哈希 ``content_hash``。哈希一致 ⇔ 锚点集一致。

磁盘布局
--------
    data/anchor_coco1000/
        anchor.json         元数据 + 内容哈希 + 逐图校验和
        images/*.jpg        1000 张原图（COCO 官方文件名）
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence

# --------------------------------------------------------------------------
# 常量
# --------------------------------------------------------------------------

PARQUET_URL = (
    "https://hf-mirror.com/datasets/yerevann/coco-karpathy/resolve/main/"
    "data/test-00000-of-00001.parquet"
)
IMAGE_BASE = "http://images.cocodataset.org/val2014/"

DEFAULT_SEED = 20260922
DEFAULT_N = 1000
DEFAULT_CAPTION_INDEX = 0


# --------------------------------------------------------------------------
# 惰性图像序列：避免把 1000 张解码后的图全部驻留内存
# --------------------------------------------------------------------------


class ImageList(Sequence):
    """按路径惰性读取的图像序列。

    为什么要惰性：1000 张 640×480 解码后约 0.9 GB，
    而编码器是分批前向的，同一时刻只需要一个 batch。
    本类让 ``CLIPExtractor`` 的 ``images[s:s+batch]`` 切片语法照常工作，
    但只有被切片取到的那几张会被解码。
    """

    def __init__(self, paths: list[str]):
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self.paths)))]
        p = self.paths[i]
        with Image.open(p) as im:
            return im.convert("RGB").copy()


# --------------------------------------------------------------------------
# 候选池
# --------------------------------------------------------------------------


def _cache_dir() -> str:
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_probe_cache")
    os.makedirs(d, exist_ok=True)
    return d


def fetch_candidates(verbose: bool = True) -> list[dict]:
    """取回 Karpathy test split 的 5000 条图文对，按 filename 字典序排列。"""
    import httpx
    import pyarrow.parquet as pq

    local = os.path.join(_cache_dir(), "coco_karpathy_test.parquet")
    if not os.path.exists(local):
        if verbose:
            print(f"[data] 下载候选池 parquet …")
        with httpx.Client(follow_redirects=True, timeout=120.0) as c:
            r = c.get(PARQUET_URL)
            r.raise_for_status()
            with open(local, "wb") as f:
                f.write(r.content)
    elif verbose:
        print(f"[data] 复用已缓存的候选池 parquet")

    rows = pq.read_table(local).to_pylist()
    for r in rows:
        r["sentences"] = [str(s).strip() for s in r["sentences"]]
    rows.sort(key=lambda r: r["filename"])          # 消除行序依赖

    fns = [r["filename"] for r in rows]
    if len(set(fns)) != len(fns):
        raise RuntimeError("filename 不唯一，无法用字典序定义确定的候选池顺序")
    if verbose:
        print(f"[data] 候选池 {len(rows)} 条，filename 唯一，已按字典序排序")
    return rows


def select_indices(n_candidates: int, n: int, seed: int) -> list[int]:
    """固定种子无放回抽样，返回**升序**下标。

    升序是刻意的：下标顺序不影响集合内容，但让 manifest 与磁盘文件名
    的顺序稳定，便于逐字节 diff 两次构建的结果。
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = rng.choice(n_candidates, size=min(n, n_candidates), replace=False)
    idx.sort()
    return [int(i) for i in idx]


# --------------------------------------------------------------------------
# 图像下载
# --------------------------------------------------------------------------


def download_one(url: str, dest: str, retries: int = 4, timeout: float = 30.0) -> dict:
    """下载单张图，返回 {ok, bytes, sha256, error, attempts}。

    已存在且非空的文件直接复用（幂等），避免重复构建时重下 170 MB。
    """
    import requests

    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        with open(dest, "rb") as f:
            b = f.read()
        return {"ok": True, "bytes": len(b),
                "sha256": hashlib.sha256(b).hexdigest(), "cached": True, "attempts": 0}

    last = None
    for a in range(retries):
        try:
            with requests.get(url, timeout=timeout, stream=True) as r:
                if r.status_code != 200:
                    last = f"HTTP {r.status_code}"
                    # 4xx 不是暂时性错误，重试无益
                    if 400 <= r.status_code < 500:
                        break
                    time.sleep(0.5 * (2**a))
                    continue
                tmp = dest + ".part"
                h = hashlib.sha256()
                nb = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(65536):
                        f.write(chunk)
                        h.update(chunk)
                        nb += len(chunk)
                os.replace(tmp, dest)
                return {"ok": True, "bytes": nb, "sha256": h.hexdigest(),
                        "cached": False, "attempts": a + 1}
        except Exception as e:                       # 网络类异常，退避重试
            last = f"{type(e).__name__}: {str(e)[:80]}"
            time.sleep(0.5 * (2**a))
    return {"ok": False, "bytes": 0, "sha256": None, "error": last, "attempts": retries}


def download_images(rows: list[dict], img_dir: str, workers: int = 12,
                    verbose: bool = True) -> list[dict]:
    """并发下载，返回与 ``rows`` 同序的结果列表。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    os.makedirs(img_dir, exist_ok=True)
    results: list[dict | None] = [None] * len(rows)
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut = {
            ex.submit(download_one, IMAGE_BASE + r["filename"],
                      os.path.join(img_dir, r["filename"])): i
            for i, r in enumerate(rows)
        }
        for f in as_completed(fut):
            i = fut[f]
            try:
                results[i] = f.result()
            except Exception as e:
                results[i] = {"ok": False, "bytes": 0, "sha256": None,
                              "error": f"{type(e).__name__}: {e}", "attempts": 0}
            done += 1
            if verbose and (done % 100 == 0 or done == len(rows)):
                el = time.time() - t0
                print(f"    {done}/{len(rows)}  {el:.0f}s  "
                      f"({done / max(el, 1e-6):.1f} 张/s)")
    return results


# --------------------------------------------------------------------------
# 构建
# --------------------------------------------------------------------------


def content_hash(items: list[dict], caption_index: int) -> str:
    """锚点集内容哈希：只覆盖**决定锚点内容**的字段。

    刻意不含下载时间、文件路径、字节大小——那些是构建产物的属性，
    不是锚点的定义。这样在另一台机器上重建同一锚点集，哈希应当一致。
    """
    h = hashlib.sha256()
    h.update(f"caption_index={caption_index}\n".encode())
    for it in items:
        h.update(it["filename"].encode())
        h.update(b"\x00")
        h.update(it["captions"][caption_index].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build(
    out_dir: str,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
    caption_index: int = DEFAULT_CAPTION_INDEX,
    workers: int = 12,
    verbose: bool = True,
) -> dict:
    """构建并落盘锚点集，返回 manifest。"""
    rows_all = fetch_candidates(verbose=verbose)
    idx = select_indices(len(rows_all), n, seed)
    rows = [rows_all[i] for i in idx]
    if verbose:
        print(f"[data] 种子 {seed} 抽出 {len(rows)} 条；"
              f"首条 = {rows[0]['filename']}，末条 = {rows[-1]['filename']}")

    img_dir = os.path.join(out_dir, "images")
    if verbose:
        print(f"[data] 下载图像到 {img_dir} …")
    res = download_images(rows, img_dir, workers=workers, verbose=verbose)

    ok = sum(1 for r in res if r["ok"])
    failed = [(rows[i]["filename"], res[i].get("error")) for i in range(len(rows))
              if not res[i]["ok"]]
    if verbose:
        tot = sum(r["bytes"] for r in res if r["ok"])
        print(f"[data] 成功 {ok}/{len(rows)}，合计 {tot / 1024**2:.1f} MB")
        for fn, err in failed[:10]:
            print(f"    **失败** {fn}  {err}")

    items = [
        {
            "filename": rows[i]["filename"],
            "cocoid": rows[i]["cocoid"],
            "imgid": rows[i]["imgid"],
            "url": rows[i]["url"],
            "captions": rows[i]["sentences"],
            "bytes": res[i]["bytes"],
            "sha256": res[i]["sha256"],
        }
        for i in range(len(rows))
    ]
    manifest = {
        "name": f"coco-karpathy-test-{len(rows)}",
        "dataset": "yerevann/coco-karpathy",
        "split": "test",
        "image_base": IMAGE_BASE,
        "seed": int(seed),
        "n": len(rows),
        "n_ok": ok,
        "caption_index": int(caption_index),
        "caption_rule": f"sentences[{caption_index}]",
        "selection_rule": "候选池按 filename 字典序排序；"
                          "np.random.default_rng(seed).choice(...) 无放回抽样；下标升序",
        "content_hash": content_hash(items, caption_index),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "items": items,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "anchor.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    if verbose:
        print(f"[data] manifest 写入 {os.path.join(out_dir, 'anchor.json')}")
        print(f"[data] content_hash = {manifest['content_hash']}")
    return manifest


# --------------------------------------------------------------------------
# 加载
# --------------------------------------------------------------------------


def load(out_dir: str, only_ok: bool = True, caption_index: int | None = None):
    """从磁盘加载锚点集，返回 ``(AnchorSet, manifest)``。

    ``only_ok=True`` 时跳过缺文件/空文件的条目（并把跳过数报告给调用方）。
    """
    from layerwise_drift import AnchorSet

    with open(os.path.join(out_dir, "anchor.json"), encoding="utf-8") as f:
        man = json.load(f)
    ci = man["caption_index"] if caption_index is None else caption_index

    img_dir = os.path.join(out_dir, "images")
    paths, texts, kept = [], [], []
    for it in man["items"]:
        p = os.path.join(img_dir, it["filename"])
        if only_ok and (not os.path.exists(p) or os.path.getsize(p) == 0):
            continue
        paths.append(p)
        texts.append(it["captions"][ci])
        kept.append(it)

    anchors = AnchorSet(
        ImageList(paths), texts,
        meta={
            "source": f"{man['dataset']}:{man['split']}",
            "seed": man["seed"],
            "n": len(paths),
            "content_hash": man["content_hash"],
            "caption_index": ci,
            "n_skipped": man["n"] - len(paths),
            # 语料特有字段，取不到就跳过（COCO 有 cocoid，Flickr30K 没有）
            "ids": [it.get("cocoid", it.get("img_id")) for it in kept],
        },
    )
    return anchors, man


def verify(out_dir: str, verbose: bool = True) -> dict:
    """校验磁盘上的锚点集与 manifest 是否一致（内容哈希 + 逐图校验和）。"""
    with open(os.path.join(out_dir, "anchor.json"), encoding="utf-8") as f:
        man = json.load(f)
    ci = man["caption_index"]
    h = content_hash(man["items"], ci)
    bad = []
    for it in man["items"]:
        p = os.path.join(out_dir, "images", it["filename"])
        if not os.path.exists(p):
            bad.append((it["filename"], "缺失"))
            continue
        with open(p, "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        if it["sha256"] and got != it["sha256"]:
            bad.append((it["filename"], "校验和不符"))
    out = {"content_hash_expected": man["content_hash"], "content_hash_actual": h,
           "content_hash_ok": h == man["content_hash"],
           "n_items": len(man["items"]), "n_bad_files": len(bad), "bad": bad[:10]}
    if verbose:
        print(f"内容哈希  期望 {out['content_hash_expected']}")
        print(f"          实得 {out['content_hash_actual']}")
        print(f"          一致 {'是' if out['content_hash_ok'] else '**否**'}")
        print(f"文件校验  {out['n_items'] - len(bad)}/{out['n_items']} 通过")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="构建真实跨模态锚点集（COCO Karpathy test）")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "anchor_coco1000"))
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    if a.verify_only:
        verify(a.out)
    else:
        build(a.out, n=a.n, seed=a.seed, workers=a.workers)
