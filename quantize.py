from pathlib import Path
from safetensors import safe_open
import numpy as np
import sys

base = Path("weights") / (sys.argv[1] if len(sys.argv) > 1 else "tars")
out = base.with_name(base.name + "8")
out.mkdir(exist_ok=True)
for p in sorted(base.glob("*.safetensors")):
    with safe_open(str(p), framework="np") as f:
        for k in f.keys():
            if k.startswith("visual."):
                continue
            dest = out / (k + ".npy")
            if dest.exists():
                continue
            w = f.get_tensor(k).astype("float32", copy=False)
            if w.ndim == 2:
                scale = np.abs(w).max(axis=1, keepdims=True).clip(min=1.0e-8) / 127
                np.save(out / (k + ".scale.npy"), scale)
                w = np.rint(w / scale).astype("int8")
            np.save(dest, w)
    print(p, flush=True)
