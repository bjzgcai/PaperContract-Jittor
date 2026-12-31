"""Read official language tensors, staging individual layers for small GPUs."""

from pathlib import Path
import os
from safetensors import safe_open
from src.models.jt_ops import jt


class Original:
    def __init__(self, model):
        self.tensors = {}
        self.resident = {}
        self.stream = os.getenv("JT_STREAM_WEIGHTS", "1") != "0"
        for file in sorted((Path("weights") / model).glob("*.safetensors")):
            with safe_open(str(file), framework="np") as f:
                for key in f.keys():
                    if key.startswith("visual."):
                        continue
                    if key in self.tensors:
                        raise ValueError("Duplicate weight " + key)
                    value = f.get_tensor(key)
                    self.tensors[key] = value
                    if not self.stream and key.startswith("model.layers."):
                        self.resident[key] = jt.array(value.astype("f", copy=False)).sync()
        if not self.tensors:
            raise FileNotFoundError("Missing safetensors for " + model)
        print(
            "Official safetensors",
            model,
            "stream",
            self.stream,
            "dtypes",
            sorted({str(v.dtype) for v in self.tensors.values()}),
            flush=True,
        )

    def __getitem__(self, key):
        if key in self.resident:
            return self.resident[key]
        return jt.array(self.tensors[key].astype("f", copy=False))

    def get(self, key, default):
        return self[key] if key in self.tensors else default
