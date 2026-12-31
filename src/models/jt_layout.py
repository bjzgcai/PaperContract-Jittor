import json
import sys
from src.models.jt_ops import Net, attention, jt, nn, np
from safetensors import safe_open
from pathlib import Path
from PIL import Image
import pymupdf as pdf


class Layout(Net):
    """Heron RT-DETRv2 inference for 640x640 RGB pages."""

    def __init__(self):
        with safe_open("weights/layout/model.safetensors", framework="np") as f:
            super().__init__(
                (k.removeprefix("model."), f.get_tensor(k))
                for k in f.keys()
                if not k.endswith("tracked")
            )
        self.labels = json.load(open("weights/layout/config.json"))["id2label"]

    def conv(self, x, p, stride=1, act=None):
        u, v = (
            ("convolution", "normalization")
            if p.startswith("backbone")
            else (("0", "1") if "_input_proj." in p else ("conv", "norm"))
        )
        w = self.w[p + "." + u + ".weight"]

        def b(name):
            return self.w[p + "." + v + "." + name].reshape(1, -1, 1, 1)

        h = nn.conv2d(x, w, stride=stride, padding=w.shape[-1] // 2)
        h = (h - b("running_mean")) * b("weight") / (b("running_var") + 1e-5).sqrt() + b("bias")
        return h if act is None else act(h)

    def backbone(self, x):
        b = "backbone.model."
        for i in range(3):
            x = self.conv(x, b + f"embedder.embedder.{i}", 2 if i == 0 else 1, nn.relu)
        x = nn.max_pool2d(x, 3, 2, 1)[:, :, :160, :160]
        out = []
        for i, d in enumerate([3, 4, 6, 3]):
            for j in range(d):
                p = b + f"encoder.stages.{i}.layers.{j}."
                down = i > 0 and j == 0
                r = x
                if j == 0:
                    r = self.conv(
                        nn.avg_pool2d(x, 2, 2) if down else x,
                        p + ("shortcut.1" if down else "shortcut"),
                    )
                h = self.conv(x, p + "layer.0", 1, nn.relu)
                h = self.conv(h, p + "layer.1", 2 if down else 1, nn.relu)
                x = nn.relu(r + self.conv(h, p + "layer.2")[:, :, : r.shape[2], : r.shape[3]])
            if i:
                out.append(self.conv(x, "encoder_input_proj." + str(i - 1)))
        return out

    def self_att(self, x, pos, p):
        q, k, v = [
            self.lin(x if t == "v" else x + pos, p + "self_attn." + t + "_proj") for t in "qkv"
        ]
        return self.ln(
            x + self.lin(attention(q, k, v, 8), p + "self_attn.out_proj"),
            p + "self_attn_layer_norm",
        )

    def ff(self, x, p, act):
        return self.ln(x + self.lin(act(self.lin(x, p + "fc1")), p + "fc2"), p + "final_layer_norm")

    def csp(self, x, p):
        h = self.conv(x, p + "conv1", 1, nn.silu)
        for i in range(3):
            k = p + f"bottlenecks.{i}."
            h = nn.silu(self.conv(h, k + "conv1") + self.conv(h, k + "conv2"))
        return h + self.conv(x, p + "conv2", 1, nn.silu)

    def encode(self, maps):
        p = "encoder.encoder.0.layers.0."
        x = maps[-1].reshape(1, 256, 400).transpose(1, 2)
        a = np.arange(20)[:, None] * 10000 ** (-np.arange(64) / 64)
        z = np.c_[np.sin(a), np.cos(a)]
        pos = jt.array(np.c_[z.repeat(20, 0), np.tile(z, (20, 1))].astype("f"))
        x = self.ff(self.self_att(x, pos, p), p, nn.gelu)
        pyramid = [x.transpose(1, 2).reshape(1, 256, 20, 20)]
        for i in range(2):
            pyramid[-1] = self.conv(pyramid[-1], f"encoder.lateral_convs.{i}", 1, nn.silu)
            h = nn.interpolate(pyramid[-1], scale_factor=2, mode="nearest")
            pyramid.append(self.csp(jt.concat([h, maps[1 - i]], 1), f"encoder.fpn_blocks.{i}."))
        out = [pyramid[-1]]
        for i in range(2):
            h = self.conv(out[-1], f"encoder.downsample_convs.{i}", 2, nn.silu)
            out.append(self.csp(jt.concat([h, pyramid[1 - i]], 1), f"encoder.pan_blocks.{i}."))
        return jt.concat(
            [
                self.conv(x, f"decoder_input_proj.{i}").reshape(1, 256, -1)
                for i, x in enumerate(out)
            ],
            2,
        ).transpose(1, 2)

    def mlp(self, x, p, depth=3):
        for i in range(depth):
            x = self.lin(x, p + ".layers." + str(i))
            if i + 1 < depth:
                x = nn.relu(x)
        return x

    def cross(self, x, pos, memory, ref, p):
        a = p + "encoder_attn."
        value = self.lin(memory, a + "value_proj").reshape(-1, 8, 32).permute(1, 2, 0)
        delta = self.lin(x + pos, a + "sampling_offsets").reshape(300, 8, 12, 2)
        points = ref.reshape(300, 1, 1, 4)
        grid = (points[..., :2] + delta * points[..., 2:] * 0.125).permute(1, 0, 2, 3) * 2 - 1
        weights = nn.softmax(self.lin(x + pos, a + "attention_weights").reshape(300, 8, 12), dim=-1)
        vals = []
        off = 0
        for i, h in enumerate((80, 40, 20)):
            v = value[:, :, off : off + h * h].reshape(8, 32, h, h)
            vals.append(nn.grid_sample(v, grid[:, :, 4 * i : 4 * i + 4], align_corners=False))
            off += h * h
        y = (
            (jt.concat(vals, 3).permute(2, 0, 3, 1) * weights.unsqueeze(-1))
            .sum(2)
            .reshape(1, 300, 256)
        )
        return self.ln(x + self.lin(y, a + "output_proj"), p + "encoder_attn_layer_norm")

    def detect(self, img):
        x = jt.array(
            np.asarray(img.resize((640, 640), Image.Resampling.BILINEAR), dtype="f").transpose(
                2, 0, 1
            )[None]
            / 255.0
        )
        mem = self.encode(self.backbone(x))
        anchors = []
        for i, n in enumerate((80, 40, 20)):
            y, x = np.indices((n, n))
            anchors.append(
                np.c_[
                    (x.flatten() + 0.5) / n,
                    (y.flatten() + 0.5) / n,
                    np.full((n * n, 2), 0.05 * 2**i),
                ]
            )
        a = np.vstack(anchors)
        valid = np.all((a > 0.01) & (a < 0.99), 1)
        h = self.ln(
            self.lin(mem * jt.array(valid.astype("f")).reshape(1, -1, 1), "enc_output.0"),
            "enc_output.1",
        )
        top = self.lin(h, "enc_score_head").numpy()[0].max(1).argsort()[-300:][::-1].copy()
        x = h[:, jt.array(top.astype("i"))]
        boxes = self.mlp(x, "enc_bbox_head") + jt.array(np.log(a[top] / (1 - a[top])).astype("f"))
        for i in range(6):
            p = f"decoder.layers.{i}."
            ref = boxes.sigmoid()
            pos = self.mlp(ref, "decoder.query_pos_head", 2)
            x = self.self_att(x, pos, p)
            x = self.ff(self.cross(x, pos, mem, ref, p), p, nn.relu)
            boxes = boxes + self.mlp(x, f"decoder.bbox_embed.{i}")
        scores = self.lin(x, "decoder.class_embed.5").sigmoid().numpy()[0]
        out = []
        for b, v in zip(boxes.sigmoid().numpy()[0], scores):
            if v.max() < 0.4:
                continue
            cx, cy, w, h = map(float, b)
            out.append(
                dict(
                    label=self.labels[str(v.argmax())],
                    score=float(v.max()),
                    box=[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                )
            )
        return sorted(out, key=lambda b: b["box"][1])


def extract(path, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    (out / "images").mkdir(exist_ok=True)
    model = Layout()
    doc = pdf.open(path)
    pages = []
    md = []
    counter = 0
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=pdf.Matrix(1.5, 1.5), colorspace=pdf.csRGB)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        regions = model.detect(im)
        pages.append(regions)
        print(f"PDF page {i + 1}: {len(regions)} regions", flush=True)
        md.append(page.get_text(sort=True))
        for r in regions:
            if r["label"] == "picture":
                counter += 1
                f = f"images/img_{counter:03d}.png"
                im.crop(
                    tuple(int(max(0, min(1, x)) * im.size[j % 2]) for j, x in enumerate(r["box"]))
                ).save(out / f)
                md.append(f"![Figure {counter}]({f})")
    (out / "layout.json").write_text(json.dumps(pages, indent=2))
    (out / "paper.md").write_text("\n\n".join(md))
    return (out / "paper.md").read_text()


if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2])
