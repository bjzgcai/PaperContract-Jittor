import numpy as np, sys, os
import jittor as jt

jt.flags.use_cuda = int(os.environ.get("JITTOR_DEVICE") == "cuda")
if jt.flags.use_cuda:
    jt.cudnn.set_max_workspace_ratio(0.005)
root = "checkpoints/ditto_pytorch/models/"
from core.models.modules import *

for cls, name, shapes in [
    (StitchingNetwork, "stitch_network", [(1, 21, 3)] * 2),
    (AppearanceFeatureExtractor, "appearance_extractor", [(1, 3, 32, 32)]),
    (MotionExtractor, "motion_extractor", [(1, 3, 64, 64)]),
    (SPADEDecoder, "decoder", [(1, 256, 4, 4)]),
    (WarpingNetwork, "warp_network", [(1, 32, 16, 64, 64), (1, 21, 3), (1, 21, 3)]),
    (LMDM, "lmdm_v0.4_hubert", [(1, 265), (1, 80, 1103)]),
]:
    if name == "warp_network" and "warp" not in sys.argv:
        continue
    rng = np.random.default_rng(12)
    with jt.no_grad():
        m = (cls(audio_feat_dim=1103) if cls == LMDM else cls()).load_model(root + name + ".pth")
        if cls == LMDM:
            shapes = [(1, 80, 265)] + shapes
        args = [jt.array(rng.normal(size=s).astype("float32")) for s in shapes]
        if cls == LMDM:
            args.append(jt.array([500]))
        y = m(*args)
        out = np.concatenate([v.numpy().ravel() for v in (y if isinstance(y, tuple) else (y,))])
        path = "checks/" + name + ".npy"
        expected = np.load(path)
        print(
            name,
            "MAE",
            abs(expected - out).mean(),
            "MAX",
            abs(expected - out).max(),
            "relL2",
            np.linalg.norm(expected - out) / np.linalg.norm(expected),
        )
        if not np.isfinite(out).all():
            raise ValueError(name)
        threshold = 5e-3 if jt.flags.use_cuda else 1e-4
        assert np.linalg.norm(expected - out) < threshold * np.linalg.norm(expected), name
