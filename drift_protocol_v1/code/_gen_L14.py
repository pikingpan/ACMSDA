"""把 ViT-L/14 的两个生成器输出以 **UTF-8** 落盘到 ``results/``。

动机（2026-10-01 16:3x，实测）
------------------------------
在**本机**用 PowerShell 的 ``>`` 重定向接住子进程 stdout，写出来的文件是
**UTF-16 LE**（首字节 ``ff fe``，每 ASCII 字符后跟一个 ``00``）。
后果：``results/g6L_sec86.md`` 被 read/grep 判为 **binary file**，
而 ``results/`` 里其它产物都是 UTF-8 ⇒ 同一目录两种编码，工具行为不一致。

修法：让 **Python 自己**开文件（``encoding="utf-8"``），不经过 shell 重定向。
本脚本就是这条纪律的可执行形式，两个产物一次生成、都不走 shell。

用法::

    python -W ignore code/_gen_L14.py

产物：

* ``results/g6L_sec86.md``   ← ``code/_g6L_sec86.py``（§8.6 草稿，供填进 note 18）
* ``results/g6L_report.txt`` ← ``code/g6_report_L.py``（L/14 判定报告全文）
"""

from __future__ import annotations

import io
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

JOBS = [
    ("code/_g6L_sec86.py", "results/g6L_sec86.md"),
    ("code/g6_report_L.py", "results/g6L_report.txt"),
]


def run_one(script_rel: str, out_rel: str) -> int:
    script = os.path.join(ROOT, script_rel)
    out = os.path.join(ROOT, out_rel)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    saved_stdout = sys.stdout
    saved_argv = list(sys.argv)
    try:
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            # 包一层：脚本内若 print 了非 ASCII，也保证按 UTF-8 编码（不依赖 locale）
            sys.stdout = io.TextIOWrapper(
                fh.buffer, encoding="utf-8", errors="replace", newline="\n"
            )
            sys.argv = [script]
            try:
                runpy.run_path(script, run_name="__main__")
                rc = 0
            except SystemExit as exc:  # 脚本用 sys.exit(rc) 收尾
                rc = int(exc.code or 0)
            finally:
                sys.stdout.flush()
                sys.stdout.detach()  # 别关掉 fh 自己管的 buffer
    finally:
        sys.stdout = saved_stdout
        sys.argv = saved_argv
    size = os.path.getsize(out)
    with open(out, "rb") as fh:
        head = fh.read(2)
    enc = "UTF-16" if head in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    flag = "OK " if enc == "utf-8" else "BAD"
    print(f"  [{flag}] {out_rel:<26} {size:>7} B  enc={enc}  rc={rc}")
    return 0 if enc == "utf-8" and rc == 0 else 1


def main() -> int:
    print("=" * 78)
    print("L/14 产物生成（Python 自己落盘，UTF-8，不过 shell 重定向）")
    print("=" * 78)
    bad = 0
    for script_rel, out_rel in JOBS:
        bad += run_one(script_rel, out_rel)
    print()
    if bad:
        print(f"结果：**{bad} 项失败**")
        return 1
    print("结果：两个产物均为 UTF-8 且 rc=0 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
