from .weights import read_weights, restore
# coding: utf-8

"""
Motion extractor(M), which directly predicts the canonical keypoints, head pose and expression deformation of the input image
"""

from jittor import nn

from .convnextv2 import convnextv2_tiny


class MotionExtractor(nn.Module):
    def __init__(self, num_kp=21, backbone="convnextv2_tiny"):
        super(MotionExtractor, self).__init__()
        self.detector = convnextv2_tiny(num_kp=num_kp, backbone=backbone)

    def execute(self, x):
        out = self.detector(x)
        return out  # pitch, yaw, roll, t, exp, scale, kp

    def load_model(self, ckpt_path):
        restore(self, read_weights(ckpt_path))
        self.eval()
        return self
