"""Environment probe: which packages are available, and is the HF mirror reachable."""
import importlib
import sys

print("python", sys.version.split()[0])
for m in ["torch", "torchvision", "open_clip", "transformers", "datasets",
          "huggingface_hub", "PIL", "numpy", "scipy", "sklearn", "pandas", "requests"]:
    try:
        mod = importlib.import_module(m)
        print("{:18s} {}".format(m, getattr(mod, "__version__", "?")))
    except Exception as e:
        print("{:18s} MISSING ({})".format(m, type(e).__name__))

try:
    import torch
    print("cuda_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
        print("vram_GB", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
except Exception as e:
    print("torch probe failed", e)

import os
print("HF_ENDPOINT env =", os.environ.get("HF_ENDPOINT"))
