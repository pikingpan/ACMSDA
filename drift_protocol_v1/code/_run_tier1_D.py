"""
_run_tier1_D.py —— 第一梯队实验 D：**caption 取法稳健性**（§9 (iv)），可断点续跑。

问题
----
`data/anchor_coco1000/anchor.json` 的 `caption_rule` 是"每图固定取 sentences[0]"
（`anchor_data.py:60` `DEFAULT_CAPTION_INDEX = 0`）。论文 §6.3 的 `tab:cca` 与
§6.6 的跨语料对比全部建立在这一条 caption 上。审稿人几乎一定会问：
**换一条 caption，这些结论还在不在？**

做法：**只动 caption，不动别的任何东西**
-----------------------------------------
对 k = 0..4 各跑一遍 COCO 的逐层分析（`exp_real_anchor.py`）与两语料对比
（`compare_corpora.py`），其余超参一字不改。k=0 是基线，也**重跑一次**：
- 若它复现既有 `exp_real_anchor.json` 的读数 ⇒ 证明新代码路径没有改变计算；
- 若不复现 ⇒ 那是必须当场查出的问题，而不是"caption 的影响"。

⚠️ 一个必须记住的陷阱（已在本批前修掉）
------------------------------------------
`exp_real_anchor.py` 的特征缓存键原本只含 `manifest["content_hash"]`，而那个
哈希是对 caption 0 算的、**不随实际载入的 caption 变**。所以直接换
`caption_index` 会**命中缓存**、拿 caption 0 的文本特征去算 caption k，于是
"换 caption 读数纹丝不动"变成一个必然的假阴性。已在 `extract_layers()` 里把
**生效的** caption 序号并进缓存键与 key（`caption_index` 现在也写进锚点 meta、
进结果 JSON）。本脚本用 `--force-extract` 再上一层保险。

产物
----
- `results/exp_real_anchor_cap{k}.json`（k=0..4，COCO）
- `results/compare_corpora_cap{k}.json`（k=0..4，COCO + Flickr30K）
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
ROOT = os.path.dirname(_HERE)
RESULT_DIR = os.path.join(ROOT, "results")
LOG = os.path.join(RESULT_DIR, "_tier1_D.log")

CAPS = (0, 1, 2, 3, 4)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def _jobs() -> list[tuple[str, list[str], str]]:
    """(名字, 额外参数, 期望产物路径)"""
    out = []
    for k in CAPS:
        out.append((f"exp_real_anchor cap{k}",
                    ["exp_real_anchor.py", "--caption-index", str(k),
                     "--force-extract"],
                    os.path.join(RESULT_DIR, f"exp_real_anchor_cap{k}.json")))
    for k in CAPS:
        out.append((f"compare_corpora cap{k}",
                    ["compare_corpora.py", "--caption-index", str(k),
                     "--force-extract"],
                    os.path.join(RESULT_DIR, f"compare_corpora_cap{k}.json")))
    return out


def _valid(path: str, want_ci: int | None = None) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return False
    if want_ci is None:
        return True
    # 两种产物的 caption_index 落点不同：exp_real_anchor 在 out["anchor"]，
    # compare_corpora 在 out["corpora"][i]
    if "anchor" in d:
        return int(d["anchor"].get("caption_index", -1)) == want_ci
    if "corpora" in d:
        return all(int(c.get("caption_index", -1)) == want_ci for c in d["corpora"])
    return False


def main() -> int:
    jobs = _jobs()
    log("=" * 100)
    log(f"第一梯队 D 驱动启动 {time.strftime('%Y-%m-%d %H:%M:%S')}　清单 {len(jobs)} 次")
    log(f"  caption 序号 {CAPS}　×（COCO 逐层 + 两语料对比）；k=0 为基线复现检验")
    log("=" * 100)

    todo = []
    for name, extra, outp in jobs:
        ci = int(extra[extra.index("--caption-index") + 1])
        if _valid(outp, ci):
            log(f"[skip] {name}（已完成）")
        else:
            todo.append((name, extra, outp, ci))
    log(f"待跑 {len(todo)} 次")
    if not todo:
        return 0

    ok = fail = 0
    t_all = time.time()
    for i, (name, extra, outp, ci) in enumerate(todo, 1):
        log(f"\n---- [{i}/{len(todo)}] {name}　开始 "
            f"（已用时 {(time.time() - t_all) / 60:.1f} min）----")
        t0 = time.time()
        rlog = os.path.join(RESULT_DIR,
                            f"_tier1_run_{extra[0].replace('.py', '')}_cap{ci}.log")
        cmd = [sys.executable, "-W", "ignore", os.path.join(_HERE, extra[0])] + extra[1:]
        log("     " + " ".join(cmd[2:]))
        try:
            with open(rlog, "w", encoding="utf-8") as fh:
                p = subprocess.run(cmd, cwd=ROOT, stdout=fh,
                                   stderr=subprocess.STDOUT, timeout=3600)
            dt = time.time() - t0
            if p.returncode == 0 and _valid(outp, ci):
                ok += 1
                log(f"[done] {name}　用时 {dt / 60:.1f} min　rc=0")
            else:
                fail += 1
                log(f"[FAIL] {name}　用时 {dt / 60:.1f} min　rc={p.returncode}"
                    f"　详见 {os.path.basename(rlog)}")
                try:
                    with open(rlog, encoding="utf-8", errors="ignore") as fh:
                        tail = "".join(fh.readlines()[-6:])
                    log("     " + tail.replace("\n", "\n     ")[:900])
                except Exception:
                    pass
        except subprocess.TimeoutExpired:
            fail += 1
            log(f"[FAIL] {name}　超时 60 min 被杀")

    log("\n" + "=" * 100)
    missing = [n for n, e, o, c in
               [(j[0], j[1], j[2], int(j[1][j[1].index("--caption-index") + 1]))
                for j in jobs]
               if not _valid(o, c)]
    log(f"收尾核对：清单 {len(jobs)} 次　成功 {ok}　失败 {fail}　缺失 {len(missing)}")
    log("  缺失清单：" + (", ".join(missing) if missing else "无 ✅"))
    log(f"总用时 {(time.time() - t_all) / 60:.1f} min")
    log("=" * 100)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
