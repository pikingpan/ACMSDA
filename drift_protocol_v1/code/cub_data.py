"""
cub_data.py
===========
CUB-200-2011（Caltech-UCSD Birds）图文锚点集与训练集的构建。

为什么必须是**细粒度**数据集
----------------------------
EXP-M1 要检验的核心断言是：$\lambda_{l,c}=\mu_l+\nu_c$（层 × 概念，低秩）
优于**任何**单一标量 $\lambda$。若概念维度没有结构（例如 40 个"颜色×形状"），
逐概念权重就没有可分配的东西，断言会被平凡地否证。
CUB 有 **200 个鸟种**，类间差异是喙形、羽色、翼纹这类细节，
正是"概念级"能起作用、也才值得验证的场景。

数据源
------
``Multimodal-Fatima/CUB_{train,test}``（CUB-200-2011 官方划分：
5994 训练 / 5794 测试，200 类）。每行含

* ``image``：图像字节（parquet 内嵌）
* ``description``：该图的自然语言描述（真实文本，非模板）
* ``label``：0–199 的类别号
* ``file_name``：形如 ``Black_Footed_Albatross_0001_796111.jpg``，
  可从中解析出**类名**，便于按概念汇报

本模块把选定子集落盘为 jpg + manifest，与 ``anchor_data.py`` 同一套
可复现性契约（固定种子、按 (label, file_name) 排序、内容哈希、逐图 sha256）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
CACHE = os.path.join(CODE_DIR, "_probe_cache", "cub")

REPO_TRAIN = "Multimodal-Fatima/CUB_train"
REPO_TEST = "Multimodal-Fatima/CUB_test"
DEFAULT_SEED = 20261001


def _hf():
    import os as _os

    _os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    _os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import hf_hub_download, list_repo_files

    return hf_hub_download, list_repo_files


def download_parquets(repo: str, verbose: bool = True) -> list[str]:
    """把某个 split 的全部 parquet 拉到本地缓存，返回本地路径。"""
    hf_hub_download, list_repo_files = _hf()
    files = [f for f in list_repo_files(repo_id=repo, repo_type="dataset")
             if f.endswith(".parquet")]
    files.sort()
    out = []
    for i, f in enumerate(files):
        p = hf_hub_download(repo_id=repo, filename=f, repo_type="dataset")
        out.append(p)
        if verbose:
            print(f"    [{repo}] {i + 1}/{len(files)} {f} "
                  f"({os.path.getsize(p) / 1024**2:.1f} MB)")
    return out


def read_rows(paths: list[str], verbose: bool = True) -> list[dict]:
    """逐 row-group 读取，避免把整份 parquet 解到内存。"""
    import pyarrow.parquet as pq

    rows = []
    for p in paths:
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["image", "description", "label",
                                               "file_name"])
            for r in t.to_pylist():
                img = r["image"]
                b = img["bytes"] if isinstance(img, dict) else img
                if not b:
                    continue
                rows.append({
                    "bytes": b,
                    "description": str(r["description"]).strip(),
                    "label": int(r["label"]),
                    "file_name": str(r["file_name"]),
                })
        if verbose:
            print(f"    读取 {os.path.basename(p)} → 累计 {len(rows)} 行")
    return rows


_CLS_RE = re.compile(r"^(.*?)_\d{4}_\d+\.jpg$")


def class_name(file_name: str) -> str:
    m = _CLS_RE.match(file_name)
    return (m.group(1) if m else file_name).replace("_", " ")


def select(rows: list[dict], n: int, seed: int, per_class_cap: int | None = None,
           verbose: bool = True) -> list[dict]:
    """按 ``(label, file_name)`` 排序后**分层**抽样：每类尽量等量。

    分层是刻意的：概念维是 200 个类，若抽样不均衡，逐概念权重会被
    样本多的类主导，$\nu_c$ 的估计在小类上不可靠。
    """
    import numpy as np

    rows = sorted(rows, key=lambda r: (r["label"], r["file_name"]))
    by_class: dict[int, list[dict]] = {}
    for r in rows:
        by_class.setdefault(r["label"], []).append(r)
    labels = sorted(by_class)
    rng = np.random.default_rng(seed)
    # 每类配额：先均分，余数按类号顺序补（确定性）
    base, rem = divmod(n, len(labels))
    quota = {lab: base + (1 if i < rem else 0) for i, lab in enumerate(labels)}
    if per_class_cap is not None:
        quota = {k: min(v, per_class_cap) for k, v in quota.items()}
    chosen = []
    for lab in labels:
        pool = by_class[lab]
        k = min(quota[lab], len(pool))
        idx = np.sort(rng.choice(len(pool), size=k, replace=False))
        chosen.extend(pool[int(i)] for i in idx)
    chosen.sort(key=lambda r: (r["label"], r["file_name"]))
    if verbose:
        from collections import Counter
        c = Counter(r["label"] for r in chosen)
        print(f"    选出 {len(chosen)} 张，覆盖 {len(c)} 类，"
              f"每类 {min(c.values())}–{max(c.values())} 张")
    return chosen


def write_split(rows: list[dict], out_dir: str, name: str, verbose: bool = True):
    """落盘 jpg + manifest，返回 manifest。"""
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    items = []
    for r in rows:
        p = os.path.join(img_dir, r["file_name"])
        if not os.path.exists(p):
            with open(p, "wb") as f:
                f.write(r["bytes"])
        items.append({
            "filename": r["file_name"],
            "label": r["label"],
            "class_name": class_name(r["file_name"]),
            "description": r["description"],
            "bytes": len(r["bytes"]),
            "sha256": hashlib.sha256(r["bytes"]).hexdigest(),
        })
    h = hashlib.sha256()
    h.update(f"{name}\n".encode())
    for it in items:
        h.update(it["filename"].encode())
        h.update(b"\x00")
        h.update(it["description"].encode("utf-8"))
        h.update(b"\n")
    man = {
        "name": name, "dataset": "Multimodal-Fatima/CUB",
        "source": REPO_TEST if "test" in name else REPO_TRAIN,
        "n": len(items), "n_classes": len({it["label"] for it in items}),
        "content_hash": h.hexdigest(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_rule": "按 (label, file_name) 排序后分层抽样，"
                          "每类配额均分、余数按类号顺序补；下标升序",
        "items": items,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    if verbose:
        print(f"    manifest → {os.path.join(out_dir, name + '.json')}")
        print(f"    content_hash = {man['content_hash']}")
        print(f"    n={man['n']}, 类别数={man['n_classes']}")
    return man


def build(n_anchor: int = 2000, n_train: int = 3000, seed: int = DEFAULT_SEED,
          anchor_dir: str | None = None, train_dir: str | None = None,
          verbose: bool = True) -> tuple[dict, dict]:
    anchor_dir = anchor_dir or os.path.join(ROOT, "data", "anchor_cub2000")
    train_dir = train_dir or os.path.join(ROOT, "data", "train_cub3000")

    print("[cub] 下载 test split parquet …")
    test_rows = read_rows(download_parquets(REPO_TEST, verbose), verbose)
    a = select(test_rows, n_anchor, seed, verbose=verbose)
    man_a = write_split(a, anchor_dir, f"cub-test-{len(a)}", verbose)

    print("[cub] 下载 train split parquet …")
    tr_rows = read_rows(download_parquets(REPO_TRAIN, verbose), verbose)
    t = select(tr_rows, n_train, seed + 1, verbose=verbose)
    # 硬断言：锚点集与训练集文件名不相交（a/t 这一层还是原始行，键是 file_name）
    fa, ft = {r["file_name"] for r in a}, {r["file_name"] for r in t}
    if fa & ft:
        raise RuntimeError(f"锚点集与训练集有 {len(fa & ft)} 个文件名重叠")
    print(f"[cub] 锚点 ∩ 训练 = 0 ✔（锚点 {len(fa)}，训练 {len(ft)}）")
    man_t = write_split(t, train_dir, f"cub-train-{len(t)}", verbose)
    man_t["disjoint_from_anchor"] = man_a["content_hash"]
    with open(os.path.join(train_dir, f"cub-train-{len(t)}.json"), "w",
              encoding="utf-8") as f:
        json.dump(man_t, f, ensure_ascii=False, indent=1)
    return man_a, man_t


def find_manifest(out_dir: str) -> str:
    """目录下唯一的 manifest 名（去 .json）。用于不写死 `cub-test-2000` 这类名字。"""
    import glob

    js = [p for p in glob.glob(os.path.join(out_dir, "*.json"))
          if os.path.basename(p) != "train.json"]
    if len(js) != 1:
        raise RuntimeError(f"{out_dir} 下找到 {len(js)} 个 manifest，"
                           f"无法自动判定：{js}")
    return os.path.basename(js[0])[:-5]


def load(out_dir: str, name: str):
    """返回 ``(ImageList, texts, labels, class_names, manifest)``。"""
    from anchor_data import ImageList

    with open(os.path.join(out_dir, f"{name}.json"), encoding="utf-8") as f:
        man = json.load(f)
    img_dir = os.path.join(out_dir, "images")
    paths, texts, labels, cnames = [], [], [], []
    for it in man["items"]:
        p = os.path.join(img_dir, it["filename"])
        if not os.path.exists(p):
            continue
        paths.append(p)
        texts.append(it["description"])
        labels.append(it["label"])
        cnames.append(it["class_name"])
    import numpy as np

    return (ImageList(paths), texts, np.array(labels), cnames, man)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-anchor", type=int, default=2000)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--anchor-dir", default=None)
    ap.add_argument("--train-dir", default=None)
    a = ap.parse_args()
    build(a.n_anchor, a.n_train, a.seed, anchor_dir=a.anchor_dir,
          train_dir=a.train_dir)
