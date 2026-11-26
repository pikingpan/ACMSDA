"""Import / syntax sanity check across the project's modules."""
import importlib
import os
import py_compile
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

print("--- import check (modules with __main__ guards) ---")
for m in ["driftmetrics", "layer_alignment", "layerwise_drift", "anchor_data",
          "exp_real_anchor", "sweep_cca", "demo_layer_alignment",
          "exp_synthetic", "why_cmnc_insensitive"]:
    try:
        importlib.import_module(m)
        print("  OK   {}".format(m))
    except Exception as e:
        print("  FAIL {}: {}: {}".format(m, type(e).__name__, e))

print("\n--- byte-compile every .py in code/ (catches syntax errors) ---")
import tempfile

tmp = os.path.join(tempfile.gettempdir(), "_dsh_pyc_check.pyc")
bad = 0
for fn in sorted(os.listdir(CODE)):
    if not fn.endswith(".py"):
        continue
    p = os.path.join(CODE, fn)
    try:
        py_compile.compile(p, doraise=True, cfile=tmp)
        print("  OK   {}".format(fn))
    except Exception as e:
        bad += 1
        print("  FAIL {}: {}".format(fn, e))
print("\nfailures: {}".format(bad))
sys.exit(1 if bad else 0)
