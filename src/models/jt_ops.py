import os
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = int(os.environ.get("JITTOR_DEVICE") == "cuda")
if jt.flags.use_cuda:
    jt.cudnn.set_max_workspace_ratio(0.004)
jt.flags.no_grad = 1
print("Jittor CUDA", jt.flags.use_cuda, os.getpid(), flush=True)


def conv(x, w, b, pad, stride=1, groups=1):
    y = nn.conv2d(
        x.transpose(1, 2).unsqueeze(2),
        w.unsqueeze(2),
        b,
        stride=(1, stride),
        padding=(0, pad),
        groups=groups,
    )
    return y.squeeze(2).transpose(1, 2)


def norm(x, eps=1e-5):
    x = x - x.mean(-1, keepdims=True)
    return x / ((x * x).mean(-1, keepdims=True) + eps).sqrt()


def attention(q, k, v, h, mask=0):
    b, n, c = q.shape
    q, k, v = [a.reshape(b, -1, h, c // h).transpose(1, 2) for a in (q, k, v)]
    weights = nn.softmax((q @ k.transpose(-2, -1)) * (c // h) ** -0.5 + mask, dim=-1)
    return (weights @ v).transpose(1, 2).reshape(b, n, c)


class Net:
    def __init__(self, weights):
        self.w = {}
        for k, v in weights:
            self.w[k] = jt.array(np.asarray(v, dtype="float32")).stop_grad().sync()

    def lin(self, x, p):
        return nn.linear(x, self.w[p + ".weight"], self.w.get(p + ".bias"))

    def ln(self, x, p, eps=1e-5):
        return norm(x, eps) * self.w[p + ".weight"] + self.w[p + ".bias"]

    def cv(self, x, p, stride=1, groups=1, pad=None):
        w = self.w[p + ".weight"]
        return conv(
            x, w, self.w.get(p + ".bias"), w.shape[-1] // 2 if pad is None else pad, stride, groups
        )
