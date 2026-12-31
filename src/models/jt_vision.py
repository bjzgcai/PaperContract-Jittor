from src.page_selection import selected_pages
import json
import os
from src.models.jt_ops import Net, attention, jt, nn, np
from safetensors import safe_open
from pathlib import Path
from PIL import Image


def rms(x, w):
    return x * (1 / ((x * x).mean(-1, keepdims=True) + 1e-6).sqrt()) * w


def rotate(x, c, s):
    a, b = x.chunk(2, -1)
    return x * c + jt.concat([-b, a], -1) * s


def visual_weights():
    base = Path("weights/tars")
    for p in sorted(base.glob("*.safetensors")):
        with safe_open(str(p), framework="np") as f:
            for k in f.keys():
                if k.startswith("visual."):
                    yield k[7:], f.get_tensor(k)


class Vision(Net):
    def __init__(self):
        super().__init__(visual_weights())

    def encode(self, file):
        H, W = 40, 72
        image = (
            np.asarray(
                Image.open(file).convert("RGB").resize((W * 14, H * 14), Image.Resampling.BICUBIC)
            )
            / 255.0
        )
        a = (image - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
        # Window order, then 2x2 patch groups, then four RGB patches.
        ids = (
            np.arange(H * W)
            .reshape(H // 8, 4, 2, W // 8, 4, 2)
            .transpose(0, 3, 1, 4, 2, 5)
            .flatten()
        )
        patch = a.reshape(H, 14, W, 14, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 3, 14, 14)[ids]
        x = jt.array(patch.astype("f").reshape(-1, 588))
        w = self.w["patch_embed.proj.weight"].sum(2).reshape(1280, 588)
        x = nn.linear(x, w)
        angle = np.outer(np.arange(W), 10000 ** (-np.arange(20) / 20))
        freq = jt.array(
            np.tile(np.c_[angle[ids // W], angle[ids % W]], (1, 2)).astype("f")
        ).reshape(-1, 1, 80)
        c, s = freq.cos(), freq.sin()
        for i in range(32):
            p = f"blocks.{i}."
            h = rms(x, self.w[p + "norm1.weight"])
            q, k, v = self.lin(h, p + "attn.qkv").chunk(3, -1)
            q, k = [rotate(t.reshape(-1, 16, 80), c, s).reshape(-1, 1280) for t in (q, k)]
            if i in (7, 15, 23, 31):
                qs, ks, vs = [t.unsqueeze(0) for t in (q, k, v)]
                h = jt.concat(
                    [
                        attention(qs[:, j : j + 360], ks, vs, 16).sync()
                        for j in range(0, H * W, 360)
                    ],
                    1,
                )
            else:
                h = attention(*[t.reshape(-1, 64, 1280) for t in (q, k, v)], 16)
            x = x + self.lin(h.reshape(-1, 1280), p + "attn.proj")
            h = rms(x, self.w[p + "norm2.weight"])
            x = (
                x
                + self.lin(
                    nn.silu(self.lin(h, p + "mlp.gate_proj")) * self.lin(h, p + "mlp.up_proj"),
                    p + "mlp.down_proj",
                )
            ).sync()
        h = rms(x, self.w["merger.ln_q.weight"]).reshape(-1, 5120)
        h = self.lin(nn.gelu(self.lin(h, "merger.mlp.0")), "merger.mlp.2")
        return h.numpy()[ids[::4].argsort()]


if __name__ == "__main__":
    model = Vision()
    root = Path(os.environ["JT_RESULT"])
    sections = json.loads((root / "script.json").read_text())["sections"]
    for i in selected_pages(len(sections)):
        dest = root / f"vision_{i}.npy"
        if dest.exists():
            continue
        out = model.encode(root / "slides" / f"final_{i}.png")
        assert np.isfinite(out).all()
        np.save(dest, out)
        print("Encoded slide", i + 1, flush=True)
