"""Use Jittor's optimized planar convolution for CPU volumes with unit stride."""

import jittor as jt
from jittor import nn


class VolumeConv(nn.Conv3d):
    def execute(self, x):
        if (
            jt.flags.use_cuda
            or self.groups != 1
            or tuple(self.stride) != (1, 1, 1)
            or tuple(self.dilation) != (1, 1, 1)
        ):
            return super().execute(x)
        b, c, d, h, w = x.shape
        oc, _, kd, kh, kw = self.weight.shape
        pd, ph, pw = self.padding
        depth = d + 2 * pd - kd + 1
        # Reindex handles zero padding along the depth axis.
        planes = x.reindex(
            [b, depth, c, kd, h, w], ["i0", "i2", f"i1+i3-{pd}", "i4", "i5"]
        ).reshape(b * depth, c * kd, h, w)
        y = nn.conv2d(planes, self.weight.reshape(oc, c * kd, kh, kw), self.bias, padding=(ph, pw))
        return y.reshape(b, depth, oc, *y.shape[-2:]).permute(0, 2, 1, 3, 4)
