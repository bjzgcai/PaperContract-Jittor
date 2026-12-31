"""Jittor execution for the four fixed Ditto ONNX graphs. Shape ops stay on host."""

from types import SimpleNamespace
import numpy as np
import jittor as jt
from jittor import nn
import onnx


def tensor(a):
    if isinstance(a, jt.Var):
        return a
    return jt.array(np.asarray(a, dtype="f"))


def unpack(t):
    a = onnx.numpy_helper.to_array(t)
    if a.dtype.kind in "iu" or not a.size:
        return a
    return tensor(a.copy()).stop_grad().sync()


def padding(x, pad):
    shape = [int(x.shape[i] + pad[i] + pad[i + 4]) for i in range(4)]
    return x.reindex(shape, [f"i{i}-{int(pad[i])}" for i in range(4)])


def evaluate(op, a, v):
    if op == "Constant":
        return a["value"]
    x, *rest = v
    axis = a.get("axis", 0)
    if op == "Pad":
        return padding(x, v[1])
    if op == "Shape":
        return np.array(x.shape)
    if op == "Identity":
        return x
    if op == "Gather":
        if isinstance(x, jt.Var):
            return x[int(v[1])]
        return np.take(x, v[1], axis=axis)
    if op == "Slice":
        args = [slice(None)] * len(x.shape)
        for i, start, end, step in zip(v[3], v[1], v[2], v[4] if len(v) > 4 else [1] * len(v[3])):
            args[int(i)] = slice(int(start), min(int(end), x.shape[int(i)]), int(step))
        return x[tuple(args)]
    if op == "Unsqueeze":
        for z in a.get("axes", rest[0] if rest else []):
            x = x.unsqueeze(int(z)) if isinstance(x, jt.Var) else np.expand_dims(x, int(z))
        return x
    if op == "Concat":
        if all(not isinstance(t, jt.Var) for t in v):
            return np.concatenate(v, axis)
        return jt.concat(v, axis)
    if op == "Resize":
        return nn.interpolate(x, size=tuple(map(int, v[3][-2:])), mode="nearest")
    if op == "Flatten":
        return x.reshape(x.shape[0], -1)
    if op == "Reshape":
        return x.reshape([int(t) or x.shape[i] for i, t in enumerate(v[1])])
    if op == "Transpose":
        return x.permute(*a["perm"])
    if op == "Conv":
        w = v[1]
        b = v[2] if len(v) > 2 else None
        d = len(w.shape) - 2
        pad = a.get("pads", [0] * 2 * d)
        if pad[:d] != pad[d:]:
            x = padding(x, [0, 0, *pad[:2], 0, 0, *pad[2:]])
            pad = [0] * 4
        stride = a.get("strides", [1] * d)
        if d == 1 and w.shape[-1] == 128:
            # Grouped HuBERT positional convolution. Unfold once per group.
            groups = a["group"]
            span = x.shape[2] + 2 * pad[0] - 127
            patches = (
                x.reshape(groups, 64, -1)
                .reindex([groups, span, 64, 128], ["i0", "i2", f"i1+i3-{pad[0]}"])
                .reshape(groups, span, -1)
            )
            result = patches @ w.reshape(groups, 64, -1).transpose(1, 2)
            return result.transpose(1, 2).reshape(1, -1, span) + b.reshape(1, -1, 1)
        if d == 1:
            return nn.conv2d(
                x.unsqueeze(2),
                w.unsqueeze(2),
                b,
                (1, stride[0]),
                (0, pad[0]),
                groups=a.get("group", 1),
            ).squeeze(2)
        return nn.conv2d(
            x,
            w,
            b,
            tuple(stride),
            tuple(pad[:2]),
            tuple(a.get("dilations", [1, 1])),
            a.get("group", 1),
        )
    if op == "BatchNormalization":
        w, b, m, s = [z.reshape(1, -1, 1, 1) for z in rest]
        return (x - m) * w / (s + a.get("epsilon", 1e-5)).sqrt() + b
    if op == "PRelu":
        return jt.where(x > 0, x, v[1] * x)
    if op == "Gemm":
        return nn.linear(x, v[1], v[2])
    if op == "MatMul":
        return x @ v[1]
    if op == "AveragePool":
        return nn.avg_pool2d(x, tuple(a["kernel_shape"]), tuple(a["strides"]))
    if op == "MaxPool":
        return nn.max_pool2d(
            x, tuple(a["kernel_shape"]), tuple(a["strides"]), tuple(a.get("pads", [0, 0])[:2])
        )
    if op == "Sigmoid":
        return x.sigmoid()
    if op == "Relu":
        return nn.relu(x)
    if op == "Softmax":
        return nn.softmax(x, dim=axis)
    if op == "ReduceMean":
        return x.mean(a["axes"], keepdims=bool(a.get("keepdims", 1)))
    if op == "Sqrt":
        return x.sqrt()
    if op == "Erf":
        return jt.erf(x)
    if op == "Add":
        return x + v[1]
    if op == "Sub":
        return x - v[1]
    if op == "Mul":
        return x * v[1]
    if op == "Pow":
        return x * x  # exported LayerNorm uses exponent 2
    if op == "Div":
        return x / v[1]
    raise NotImplementedError(op)


class Graph:
    def __init__(self, path, **kwargs):
        g = onnx.load(path).graph
        self.inputs = [SimpleNamespace(name=v.name) for v in g.input]
        self.outputs = [SimpleNamespace(name=v.name) for v in g.output]
        self.data = {v.name: unpack(v) for v in g.initializer}
        self.nodes = []
        for node in g.node:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "Constant":
                attrs["value"] = unpack(attrs["value"])
            self.nodes.append((node.op_type, attrs, list(node.input), node.output[0]))

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def run(self, names, feeds):
        vals = dict(self.data)
        vals.update({k: tensor(v) for k, v in feeds.items()})
        for op, a, keys, key in self.nodes:
            try:
                vals[key] = evaluate(op, a, [vals.get(k) for k in keys])
            except Exception as e:
                raise RuntimeError(
                    (op, key, [(k, getattr(vals.get(k), "shape", None)) for k in keys])
                ) from e
        return [vals[k].numpy() for k in (names or [v.name for v in self.outputs])]
