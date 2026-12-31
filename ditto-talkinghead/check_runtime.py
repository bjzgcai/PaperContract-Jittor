"""Run full-size inference on synthetic inputs without writing any video."""

import sys
import numpy as np
from inference import StreamSDK
from core.models.appearance_extractor import AppearanceExtractor
from core.models.motion_extractor import MotionExtractor
from core.models.stitch_network import StitchNetwork
from core.models.lmdm import LMDM

root = "checkpoints/ditto_pytorch"
sdk = StreamSDK("checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", root)
models = root + "/models/"
image = np.random.default_rng(20).random((1, 3, 256, 256), dtype=np.float32)
feat = AppearanceExtractor(models + "appearance_extractor.pth")(image)
kp = MotionExtractor(models + "motion_extractor.pth")(image)["kp"].reshape(1, 21, 3)
motion = LMDM(models + "lmdm_v0.4_hubert.pth", audio_feat_dim=1103)
seq = motion(np.zeros((1, 265), np.float32), np.zeros((1, 80, 1103), np.float32), 4)
assert seq.shape == (1, 80, 265) and np.isfinite(seq).all()
drive = StitchNetwork(models + "stitch_network.pth")(kp, kp)
frame = sdk.decode_f3d(sdk.warp_f3d(feat, kp, drive))
assert frame.shape == (512, 512, 3) and np.isfinite(frame).all()
assert "torch" not in sys.modules
print("PASS SDK", seq.shape, frame.shape, "torch not imported")
