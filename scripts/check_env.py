"""Fail if the isolated inference environment cannot execute a CUDA convolution."""

import importlib.util
import sys

if sys.version_info[:2] != (3, 10) or sys.prefix == sys.base_prefix:
    raise SystemExit("Use the project Python 3.10 virtual environment")
if importlib.util.find_spec("torch") is not None:
    raise SystemExit("Please use a clean environment without PyTorch")
import filetype
import cv2, librosa, soundfile, onnx, pymupdf, safetensors, tokenizers, ml_dtypes
import jittor as jt

jt.flags.use_cuda = 1
out = jt.nn.conv2d(jt.ones((1, 1, 4, 4)), jt.ones((1, 1, 3, 3))).numpy()
if not jt.flags.use_cuda or out.shape != (1, 1, 2, 2) or not (out == 9).all():
    raise RuntimeError("CUDA convolution check failed")
print(f"Jittor {jt.__version__} CUDA convolution passed. PyTorch absent.")
