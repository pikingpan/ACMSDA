"""核对 note 13/14 引用的关键数字。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def m1(tag):
    with open(os.path.join(ROOT, "results", f"m1_{tag}.json"),
              encoding="utf-8") as f:
        return json.load(f)


print("== 曲线单种子天花板（种子 20261002）==")
z = m1("het_big")["anchor_bench"]["class_acc"]
p = m1("het_g01")["anchor_bench"]["class_acc"]
print(f"  λ=0  锚点类准确率 {z:.4f}")
print(f"  λ=0.1             {p:.4f}")
print(f"  差 = {p - z:+.4f}  → note 13 表中写 +0.0087 "
      f"{'OK' if abs((p - z) - 0.0087) < 5e-5 else 'MISMATCH'}")

print("\n== 配对均值（5 种子）==")
pairs = [("het_big", "het_g01"),
         ("het_big_s2", "het_g01_s20261011"),
         ("het_big_s20261012", "het_g01_s20261012"),
         ("het_big_s20261013", "het_g01_s20261013"),
         ("het_big_s20261014", "het_g01_s20261014")]
ds = []
for a, b in pairs:
    d = (m1(b)["anchor_bench"]["class_acc"]
         - m1(a)["anchor_bench"]["class_acc"])
    ds.append(d)
    print(f"  {m1(a)['seed']}  {a:<20}→{b:<28} {d:+.4f}")
import numpy as np
ds = np.array(ds)
print(f"  均值 {ds.mean():+.4f}  SD {ds.std(ddof=1):.4f}  "
      f"正向 {int((ds > 0).sum())}/{len(ds)}")
print(f"  → note 13/14 写 +0.0089 "
      f"{'OK' if abs(ds.mean() - 0.0089) < 5e-5 else 'MISMATCH'}")

print("\n== 噪声地板 ==")
for name, fn in [("验证 cls_acc", lambda m: m["val"]["cls_acc"]),
                 ("锚点 类准确率",
                  lambda m: m["anchor_bench"]["class_acc"]),
                 ("锚点 i2t R@1", lambda m: m["anchor_bench"]["i2t_R@1"])]:
    v = np.array([fn(m1(t)) for t, _ in pairs])
    print(f"  {name:<16} 均值 {v.mean():.4f}  SD {v.std(ddof=1):.4f}")

print("\n== 功效估算 ==")
sd_paired = ds.std(ddof=1)
for delta in (0.0089, 0.0045, 0.0030, 0.0020):
    n = 7.849 * (sd_paired / delta) ** 2
    print(f"  δ={delta:.4f} → n={n:.1f}（取整 {int(np.ceil(n))}）"
          f"  ≈ {int(np.ceil(n)) * 6} 次运行")

print("\n== note 13 §4 引用的 3/12 份额上界 ==")
dj = json.load(open(os.path.join(ROOT, "results",
                                "concept_drift_het_big.json"),
                   encoding="utf-8"))
mask = np.array(dj["gate"]["mask"], bool)
print(f"  门控通过 {mask.sum()}/{len(mask)} 层")
print(f"  0.0089 × {mask.sum()}/{len(mask)} = "
      f"{0.0089 * mask.sum() / len(mask):.4f}")
