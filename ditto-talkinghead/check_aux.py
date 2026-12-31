import subprocess, sys

if __name__ == "__main__" and len(sys.argv) == 1:
    for name in (
        "face_mesh",
        "blaze_face",
        "det_10g",
        "2d106det",
        "landmark203",
        "hubert_streaming_fix_kv",
    ):
        subprocess.run([sys.executable, __file__, name], check=True)
    sys.exit(0)
from core.utils.graph import Graph
import jittor as jt, numpy as np, onnxruntime as ort, sys

jt.flags.use_cuda = 1
jt.cudnn.set_max_workspace_ratio(0.004)
for stem, shape in [
    ("face_mesh", (1, 256, 256, 3)),
    ("blaze_face", (1, 128, 128, 3)),
    ("det_10g", (1, 3, 512, 512)),
    ("2d106det", (1, 3, 192, 192)),
    ("landmark203", (1, 3, 224, 224)),
    ("hubert_streaming_fix_kv", (1, 6480)),
]:
    if len(sys.argv) > 1 and stem not in sys.argv:
        continue
    print(stem, flush=True)
    path = "checkpoints/ditto_pytorch/aux_models/" + stem + ".onnx"
    g = Graph(path)
    inputs = {g.inputs[0].name: np.random.default_rng(0).standard_normal(shape).astype("f")}
    ref = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, inputs)
    actual = g.run(None, inputs)
    for a, b in zip(actual, ref):
        assert a.shape == b.shape
        err = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-5)
        print(a.shape, np.max(abs(a - b)), err)
        assert np.isfinite(a).all() and (err < 0.005 or np.max(abs(a - b)) < 1e-5)
    del g
    jt.gc()
