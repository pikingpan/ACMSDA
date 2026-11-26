"""
flickr_data.py
==============
**跨语料复核用的第二锚点集**：Flickr30K test split。

为什么要第二个语料
------------------
COCO 与 Flickr30K 的图像分布、caption 风格、标注规范都不同
（Flickr30K 的 caption 更长、更口语、含更多人物与社交场景；
COCO 的更像"物体清单"）。若逐层 CCA 曲线只在 COCO 上成立，
那它就是单语料的偶然，不能作为创新点 3 的依据。

为什么需要 Range 局部解压
------------------------
HF 上的 ``nlphuji/flickr30k`` **只提供单个 4.19 GB 的 zip**，
而 test split 只要 1000 张图（约 60 MB）。整包下载是 98% 的浪费。
本模块直接对远端 zip 做 HTTP Range 读取：

1. 取末尾 128 KB → 定位 EOCD（含 ZIP64 情形）→ 得到中央目录偏移与长度；
2. 取中央目录（约 2 MB）→ 解析出全部条目的名字、压缩方式、大小、局部头偏移；
3. 对需要的条目：取局部头（30 B + 名 + 扩展）算出数据起点，再取压缩数据，
   用 zlib 解压。

**ZIP64 是必需的**：该 zip 为 4 390 240 817 B > 2^32，中央目录偏移与条目数
都落在 ZIP64 记录里，只读经典 EOCD 会拿到 0xFFFFFFFF 的哨兵值。

可复现性契约与 ``anchor_data.py`` 完全一致
-----------------------------------------
候选池按 ``filename`` 字典序排序 → 固定种子无放回抽样 → 下标升序 →
每图取第 ``caption_index`` 条 caption（默认 ``raw[0]``）→ 写 manifest 与内容哈希。
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time

from anchor_data import ImageList, content_hash, verify   # noqa: F401  (re-export)

ZIP_URL = ("https://hf-mirror.com/datasets/nlphuji/flickr30k/resolve/main/"
           "flickr30k-images.zip")
CSV_URL = ("https://hf-mirror.com/datasets/nlphuji/flickr30k/resolve/main/"
           "flickr_annotations_30k.csv")

DEFAULT_SEED = 20260924
DEFAULT_N = 1000
DEFAULT_CAPTION_INDEX = 0

SIG_EOCD = b"PK\x05\x06"
SIG_EOCD64 = b"PK\x06\x06"
SIG_LOC64 = b"PK\x06\x07"
SIG_CD = b"PK\x01\x02"
SIG_LFH = b"PK\x03\x04"

# zip 内的条目都带这一层目录前缀；CSV 里的 filename 不含前缀
IMAGE_PREFIX = "flickr30k-images/"

_UA = {"User-Agent": "acmsda-anchor-builder/1.0"}


def entry_name(filename: str) -> str:
    return IMAGE_PREFIX + filename


def _cache_dir() -> str:
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_probe_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _client(**kw):
    import httpx
    return httpx.Client(follow_redirects=True, timeout=kw.pop("timeout", 120.0),
                        headers=_UA, **kw)


# --------------------------------------------------------------------------
# 远端 zip 的目录解析
# --------------------------------------------------------------------------


def parse_zip_directory(verbose: bool = True) -> dict[str, dict]:
    """只取中央目录，返回 {条目名: {offset, csize, usize, method}}。

    全程约 2 MB 传输，不下载任何图像数据。
    """
    with _client() as c:
        total = None
        r = c.head(ZIP_URL)
        if r.headers.get("content-length"):
            total = int(r.headers["content-length"])
        if total is None:
            r = c.get(ZIP_URL, headers={"Range": "bytes=0-0"})
            total = int(r.headers["content-range"].split("/")[1])

        tail_len = min(131072, total)
        r = c.get(ZIP_URL, headers={"Range": f"bytes={total - tail_len}-{total - 1}"})
        r.raise_for_status()
        tail = r.content
        tail_base = total - len(tail)

        eocd_at = tail.rfind(SIG_EOCD)
        if eocd_at < 0:
            raise RuntimeError("未找到 EOCD，文件不是有效 zip")
        (_disk, _cddisk, _n_disk, n_total, cd_size, cd_off, _clen) = struct.unpack_from(
            "<HHHHIIH", tail, eocd_at + 4)

        loc_at = tail.rfind(SIG_LOC64, 0, eocd_at)
        z64 = loc_at >= 0
        if z64:
            z64_off = struct.unpack_from("<Q", tail, loc_at + 8)[0]
            if verbose:
                print(f"[flickr] 检测到 ZIP64（zip 总长 {total:,} B > 2^32），"
                      f"改用 ZIP64 EOCD")
            # ZIP64 EOCD 记录可能不在我们取的尾部窗口里
            if z64_off >= tail_base:
                blk = tail[z64_off - tail_base:]
            else:
                rr = c.get(ZIP_URL, headers={"Range": f"bytes={z64_off}-{z64_off + 127}"})
                rr.raise_for_status()
                blk = rr.content
            if blk[:4] != SIG_EOCD64:
                raise RuntimeError("ZIP64 EOCD 定位失败")
            n_total = struct.unpack_from("<Q", blk, 32)[0]
            cd_size = struct.unpack_from("<Q", blk, 40)[0]
            cd_off = struct.unpack_from("<Q", blk, 48)[0]
        elif cd_off == 0xFFFFFFFF or n_total == 0xFFFF:
            raise RuntimeError("出现 ZIP64 哨兵值但未找到 locator")

        if verbose:
            print(f"[flickr] 中央目录：{n_total:,} 条，{cd_size / 1024**2:.2f} MB "
                  f"@ offset {cd_off:,}")

        r = c.get(ZIP_URL, headers={"Range": f"bytes={cd_off}-{cd_off + cd_size - 1}"})
        r.raise_for_status()
        cd = r.content
        if len(cd) != cd_size:
            raise RuntimeError(f"中央目录长度不符：得 {len(cd)}，期望 {cd_size}")

    entries: dict[str, dict] = {}
    p = 0
    while p < len(cd) - 4 and cd[p:p + 4] == SIG_CD:
        (flags, method, _t, _d, _crc, csize, usize, nlen, elen, clen,
         _ds, _ia, _ea, off) = struct.unpack_from("<HHHHIIIHHHHHII", cd, p + 8)
        name = cd[p + 46: p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen: p + 46 + nlen + elen]

        # ZIP64 扩展字段：按顺序补齐被置为 0xFFFFFFFF 的字段
        if (usize == 0xFFFFFFFF or csize == 0xFFFFFFFF or off == 0xFFFFFFFF):
            q = 0
            while q + 4 <= len(extra):
                hid, hsz = struct.unpack_from("<HH", extra, q)
                if hid == 0x0001:
                    v = extra[q + 4: q + 4 + hsz]
                    k = 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack_from("<Q", v, k)[0]; k += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack_from("<Q", v, k)[0]; k += 8
                    if off == 0xFFFFFFFF:
                        off = struct.unpack_from("<Q", v, k)[0]; k += 8
                    break
                q += 4 + hsz
        entries[name] = {"offset": off, "csize": csize, "usize": usize,
                         "method": method, "flags": flags}
        p += 46 + nlen + elen + clen
    return entries


# --------------------------------------------------------------------------
# 单条目抽取
# --------------------------------------------------------------------------


def extract_entry(client, entry: dict, name: str, max_retries: int = 4) -> bytes:
    """取局部头算出数据起点，再取压缩数据并解压。"""
    import zlib

    off = entry["offset"]
    last = None
    for a in range(max_retries):
        try:
            # 局部头固定 30 B，名与扩展长度在其尾部
            r = client.get(ZIP_URL, headers={"Range": f"bytes={off}-{off + 29}"})
            r.raise_for_status()
            if r.content[:4] != SIG_LFH:
                raise RuntimeError(f"局部头签名不符：{r.content[:4]!r}")
            nlen, elen = struct.unpack_from("<HH", r.content, 26)
            dstart = off + 30 + nlen + elen
            r = client.get(ZIP_URL, headers={
                "Range": f"bytes={dstart}-{dstart + entry['csize'] - 1}"})
            r.raise_for_status()
            raw = r.content
            if len(raw) != entry["csize"]:
                raise RuntimeError(f"数据长度不符：得 {len(raw)}，"
                                   f"期望 {entry['csize']}")
            if entry["method"] == 0:
                data = raw
            elif entry["method"] == 8:
                data = zlib.decompress(raw, -15)
            else:
                raise RuntimeError(f"不支持的压缩方式 {entry['method']}")
            if len(data) != entry["usize"]:
                raise RuntimeError(f"解压后长度不符：得 {len(data)}，"
                                   f"期望 {entry['usize']}")
            return data
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:90]}"
            time.sleep(0.4 * (2**a))
    raise RuntimeError(f"抽取 {name} 失败：{last}")


def _worker(args):
    name, entry, dest = args
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        with open(dest, "rb") as f:
            b = f.read()
        return {"ok": True, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
                "cached": True, "error": None}
    try:
        with _client(timeout=60.0) as c:
            data = extract_entry(c, entry, name)
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
        return {"ok": True, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), "cached": False,
                "error": None}
    except Exception as e:
        return {"ok": False, "bytes": 0, "sha256": None,
                "error": f"{type(e).__name__}: {str(e)[:120]}"}


# --------------------------------------------------------------------------
# 标注
# --------------------------------------------------------------------------


def fetch_candidates(verbose: bool = True) -> list[dict]:
    """取回 Flickr30K 全部 31014 条图文对，按 filename 字典序排列。"""
    import csv
    import httpx

    local = os.path.join(_cache_dir(), "flickr_annotations_30k.csv")
    if not os.path.exists(local):
        if verbose:
            print("[flickr] 下载标注 CSV …")
        with httpx.Client(follow_redirects=True, timeout=180.0, headers=_UA) as c:
            r = c.get(CSV_URL)
            r.raise_for_status()
            with open(local, "wb") as f:
                f.write(r.content)

    with open(local, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = []
    for r in rows:
        caps = json.loads(r["raw"])
        caps = [str(s).strip() for s in caps]
        if not caps:
            continue
        items.append({"filename": r["filename"], "split": r["split"],
                      "captions": caps})
    items.sort(key=lambda r: r["filename"])
    fns = [r["filename"] for r in items]
    if len(set(fns)) != len(fns):
        raise RuntimeError("filename 不唯一，无法用字典序定义确定的候选池顺序")
    if verbose:
        from collections import Counter
        print(f"[flickr] 候选池 {len(items)} 条，"
              f"split 分布 {dict(Counter(r['split'] for r in items))}")
    return items


# --------------------------------------------------------------------------
# 构建
# --------------------------------------------------------------------------


def build(out_dir: str, n: int = DEFAULT_N, seed: int = DEFAULT_SEED,
          split: str = "test", caption_index: int = DEFAULT_CAPTION_INDEX,
          workers: int = 8, verbose: bool = True) -> dict:
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor, as_completed

    all_items = fetch_candidates(verbose=verbose)
    pool = [r for r in all_items if r["split"] == split]
    pool.sort(key=lambda r: r["filename"])
    if verbose:
        print(f"[flickr] split='{split}' 候选 {len(pool)} 条")

    if n >= len(pool):
        chosen = pool
    else:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(pool), size=n, replace=False))
        chosen = [pool[int(i)] for i in idx]
    if verbose:
        print(f"[flickr] 选出 {len(chosen)} 条；"
              f"首 {chosen[0]['filename']}，末 {chosen[-1]['filename']}")

    if verbose:
        print("[flickr] 解析远端 zip 中央目录 …")
    entries = parse_zip_directory(verbose=verbose)
    missing = [r["filename"] for r in chosen
               if entry_name(r["filename"]) not in entries]
    if missing:
        raise RuntimeError(f"{len(missing)} 个文件名不在 zip 中央目录里，"
                           f"例如 {missing[:5]}")

    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    jobs = [(entry_name(r["filename"]), entries[entry_name(r["filename"])],
             os.path.join(img_dir, r["filename"])) for r in chosen]

    res: list[dict | None] = [None] * len(jobs)
    t0, done = time.time(), 0
    if verbose:
        print(f"[flickr] Range 抽取 {len(jobs)} 张到 {img_dir} …")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut = {ex.submit(_worker, j): i for i, j in enumerate(jobs)}
        for f in as_completed(fut):
            i = fut[f]
            try:
                res[i] = f.result()
            except Exception as e:
                res[i] = {"ok": False, "bytes": 0, "sha256": None,
                          "error": f"{type(e).__name__}: {e}"}
            done += 1
            if verbose and (done % 100 == 0 or done == len(jobs)):
                el = time.time() - t0
                print(f"    {done}/{len(jobs)}  {el:.0f}s  "
                      f"({done / max(el, 1e-6):.1f} 张/s)")

    ok = sum(1 for r in res if r["ok"])
    if verbose:
        tot = sum(r["bytes"] for r in res if r["ok"])
        print(f"[flickr] 成功 {ok}/{len(jobs)}，合计 {tot / 1024**2:.1f} MB")
        for i, r in enumerate(res):
            if not r["ok"]:
                print(f"    **失败** {chosen[i]['filename']}  {r.get('error')}")

    items = [{
        "filename": chosen[i]["filename"],
        "captions": chosen[i]["captions"],
        "bytes": res[i]["bytes"],
        "sha256": res[i]["sha256"],
    } for i in range(len(chosen))]

    manifest = {
        "name": f"flickr30k-{split}-{len(chosen)}",
        "dataset": "nlphuji/flickr30k",
        "split": split,
        "image_source": ZIP_URL + " (HTTP Range 局部解压)",
        "seed": int(seed),
        "n": len(chosen),
        "n_ok": ok,
        "caption_index": int(caption_index),
        "caption_rule": f"raw[{caption_index}]",
        "selection_rule": "候选池按 filename 字典序排序；"
                          "np.random.default_rng(seed).choice(...) 无放回抽样；下标升序"
                          if n < len(pool) else
                          "split 全量，按 filename 字典序",
        "content_hash": content_hash(items, caption_index),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "items": items,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "anchor.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    if verbose:
        print(f"[flickr] manifest 写入 {os.path.join(out_dir, 'anchor.json')}")
        print(f"[flickr] content_hash = {manifest['content_hash']}")
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="构建 Flickr30K 锚点集（Range 局部解压）")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "anchor_flickr1000"))
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    if a.verify_only:
        verify(a.out)
    else:
        build(a.out, n=a.n, seed=a.seed, split=a.split, workers=a.workers)
