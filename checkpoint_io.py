"""Tensor-only reader for the ZIP state dictionaries used by PaperContract."""

from collections import OrderedDict
import io, pickle, zipfile, pickletools
from pathlib import Path
import numpy as np


def rebuild(storage, offset, shape, stride, *unused):
    buf, dtype = storage
    if type(offset) != int or offset < 0 or len(shape) != len(stride) or len(shape) > 16:
        raise ValueError("Invalid tensor geometry")
    if any(type(v) != int or v < 0 for v in (*shape, *stride)):
        raise ValueError("Invalid tensor dimension")
    return np.ndarray(
        shape, dtype, buf, offset * dtype.itemsize, tuple(v * dtype.itemsize for v in stride)
    ).copy()


class TensorReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): rebuild,
            ("torch._utils", "_rebuild_tensor"): rebuild,
            ("torch", "FloatStorage"): np.dtype("<f4"),
            ("torch", "HalfStorage"): np.dtype("<f2"),
            ("torch", "LongStorage"): np.dtype("<i8"),
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported checkpoint global {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, ref):
        tag, dtype, key, device, count = ref
        if tag != "storage" or not isinstance(dtype, np.dtype) or not key.isdecimal():
            raise ValueError("Invalid storage")
        entry = self.archive.getinfo(self.base + "data/" + key)
        if entry.file_size != count * dtype.itemsize or entry.file_size > 2**31:
            raise ValueError("Storage size mismatch")
        return self.archive.read(entry), dtype


def read_state(path):
    with zipfile.ZipFile(path) as z:
        (meta,) = [n for n in z.namelist() if n.endswith("/data.pkl")]
        base = meta[:-8]
        if base + "byteorder" in z.namelist() and z.read(base + "byteorder") != b"little":
            raise ValueError("Expected little-endian checkpoint")
        if z.getinfo(meta).file_size > 16 * 1024**2:
            raise ValueError("Oversized metadata")
        data = z.read(meta)
        if any(op.name.startswith("EXT") for op, _, _ in pickletools.genops(data)):
            raise pickle.UnpicklingError("Pickle extensions not supported")
        reader = TensorReader(io.BytesIO(data))
        reader.archive, reader.base = z, base
        return reader.load()


def normalized(state):
    weights = {
        k.removeprefix("module."): v
        for k, v in state.items()
        if not k.endswith("num_batches_tracked")
    }
    for key in list(weights):
        if not key.endswith("weight_orig"):
            continue
        prefix = key[:-5]
        w = weights.pop(key)
        u = weights.pop(prefix + "_u")
        v = weights.pop(prefix + "_v")
        sigma = u @ (w.reshape(len(u), -1) @ v)
        if not np.isfinite(sigma) or sigma == 0:
            raise ValueError(key)
        weights[prefix] = w / sigma
    return weights


def load_weights(path, legacy=None):
    path = Path(path)
    if not path.exists() and legacy and Path(legacy).is_file():
        import os

        if os.getenv("JT_REQUIRE_ORIGINAL") != "1":
            print("Legacy NPZ:", legacy, flush=True)
            with np.load(legacy, allow_pickle=False) as archive:
                return dict(archive)
    print("Original checkpoint:", path, flush=True)
    state = read_state(path)
    if path.name == "lmdm_v0.4_hubert.pth":
        state = state["model_state_dict"]
    if path.name == "stitch_network.pth":
        state = state["retarget_shoulder"]
    return normalized(state)
