from src.page_selection import selected_pages
from src.models.checkpoint_io import load_weights
import json
import os
from src.models.jt_ops import Net, attention, jt, nn, norm, np
from safetensors import safe_open
import soundfile as sf
import librosa, re
from pathlib import Path


class Voice(Net):
    def __init__(self):
        with safe_open("weights/f5/model_1250000.safetensors", framework="np") as f:
            super().__init__(
                (k.removeprefix("ema_model.transformer."), f.get_tensor(k))
                for k in f.keys()
                if k.startswith("ema_model.transformer.")
            )
        self.vocab = {
            c: i + 1 for i, c in enumerate(Path("weights/vocab.txt").read_text().splitlines())
        }
        vocos = load_weights("weights/vocos/pytorch_model.bin")
        self.w.update({k: jt.array(v) for k, v in vocos.items()})
        self.fb = vocos["feature_extractor.mel_spec.mel_scale.fb"]

    def decode(self, x):
        x = self.ln(self.cv(x, "backbone.embed"), "backbone.norm", 1e-6)
        for i in range(8):
            p = f"backbone.convnext.{i}."
            h = self.ln(self.cv(x, p + "dwconv", groups=512), p + "norm", 1e-6)
            x = (
                x
                + self.lin(nn.gelu(self.lin(h, p + "pwconv1")), p + "pwconv2") * self.w[p + "gamma"]
            )
        z = self.lin(self.ln(x, "backbone.final_layer_norm", 1e-6), "head.out").numpy()[0].T
        m, a = np.split(z, 2)
        return librosa.istft(np.exp(np.minimum(m, np.log(100)) + 1j * a), hop_length=256)

    def text(self, s, n):
        ids = np.zeros((2, n), np.int32)
        ids[0, : len(s)] = [self.vocab.get(c, 1) for c in s]
        mask = jt.array((ids[:1, :, None] != 0).astype("f"))
        pos = np.outer(np.arange(n), 10000 ** (-np.arange(256) / 256))
        h = self.w["text_embed.text_embed.weight"][jt.array(ids)]
        x = (h + jt.array(np.c_[np.cos(pos), np.sin(pos)].astype("f"))) * mask
        for i in range(4):
            p = f"text_embed.text_blocks.{i}."
            h = self.ln(self.cv(x, p + "dwconv", groups=512), p + "norm", 1e-6)
            h = nn.gelu(self.lin(h, p + "pwconv1"))
            g = (h * h).sum(1, keepdims=True).sqrt()
            h = (
                h
                + self.w[p + "grn.gamma"] * h * g / (g.mean(-1, keepdims=True) + 1e-6)
                + self.w[p + "grn.beta"]
            )
            x = (x + self.lin(h, p + "pwconv2")) * mask
        return x.sync()

    def predict(self, y, cond, text, t):
        a = 1000 * t * np.exp(-np.arange(128) * np.log(10000) / 127)
        time = jt.array(np.r_[np.sin(a), np.cos(a)].astype("f")).reshape(1, 256)
        time = nn.silu(
            self.lin(nn.silu(self.lin(time, "time_embed.time_mlp.0")), "time_embed.time_mlp.2")
        )
        x = self.lin(jt.concat([jt.concat([y, y], 0), cond, text], -1), "input_embed.proj")
        h = x
        for i in (0, 2):
            h = self.cv(h, "input_embed.conv_pos_embed.conv1d." + str(i), groups=16)
            h = h * (jt.maximum(h, 0) + (1 + (-h.abs()).exp()).log()).tanh()
        x = x + h
        n = x.shape[1]
        angle = jt.arange(n).float().reshape(n, 1) * self.w["rotary_embed.inv_freq"]
        c, s = angle.cos().reshape(1, n, 1, 32), angle.sin().reshape(1, n, 1, 32)

        def rope(v):
            z = v.reshape(2, n, 16, 32, 2)
            a, b = z[..., 0], z[..., 1]
            return jt.stack([a * c - b * s, b * c + a * s], -1).reshape(2, n, 1024)

        for i in range(22):
            p = f"transformer_blocks.{i}."
            a, b, g, d, e, f = self.lin(time, p + "attn_norm.linear").chunk(6, -1)
            h = norm(x, 1e-6) * (1 + b) + a
            q, k, v = [self.lin(h, p + "attn.to_" + j) for j in "qkv"]
            h = attention(rope(q), rope(k), v, 16)
            x = x + g * self.lin(h, p + "attn.to_out.0")
            h = self.lin(norm(x, 1e-6) * (1 + e) + d, p + "ff.ff.0.0")
            h = 0.5 * h * (1 + (0.79788456 * (h + 0.044715 * h**3)).tanh())
            x = x + f * self.lin(h, p + "ff.ff.2")
            if i % 4 == 3:
                x.sync()
        scale, shift = self.lin(time, "norm_out.linear").chunk(2, -1)
        pred = self.lin(norm(x, 1e-6) * (1 + scale) + shift, "proj_out")
        return 3 * pred[:1] - 2 * pred[1:]

    def infer(self, ref_file, ref_text, gen_text, file_wave, seed=42, speed=1.0):
        self.setup(ref_file, ref_text)
        wave = self.synth(gen_text, seed, 32, speed or 1.0)
        sf.write(file_wave, wave, 24000)
        return wave, 24000, None

    def setup(self, path, ref):
        a, _ = librosa.load(path, sr=24000)
        rms = np.mean(a * a) ** 0.5
        self.vol = min(1, rms / 0.1)
        mel = (
            np.abs(librosa.stft(a / self.vol, n_fft=1024, hop_length=256, pad_mode="reflect")).T
            @ self.fb
        )
        self.ref = np.log(mel.clip(1e-5))
        self.prefix = ref.strip() + " "

    def synth(self, line, seed, steps=32, speed=1.0):
        r = len(self.ref)
        n = r + int(r * len(line.encode()) / len(self.prefix.encode()) / speed)
        text = self.text(self.prefix + line, n)
        cond = np.zeros((2, n, 100), "f")
        cond[0, :r] = self.ref
        cond = jt.array(cond)
        y = jt.array(np.random.default_rng(seed).normal(size=(1, n, 100)).astype("f"))
        ts = 1 - np.cos(np.linspace(0, np.pi / 2, steps + 1))
        for t, dt in zip(ts, np.diff(ts)):
            y = (y + float(dt) * self.predict(y, cond, text, t)).sync()
        wav = self.decode(y[:, r:]) * self.vol
        assert np.isfinite(wav).all() and np.std(wav) > 1e-4
        return wav


if __name__ == "__main__":
    root = Path(os.environ["JT_RESULT"])
    v = Voice()
    v.setup(os.environ["JT_REF_AUDIO"], (root / "reference.txt").read_text())
    (root / "speech").mkdir(exist_ok=True)
    sections = json.loads((root / "script.json").read_text())["sections"]
    for i in selected_pages(len(sections)):
        section = sections[i]
        path = root / "speech" / f"{i}.wav"
        if path.exists():
            continue
        chunks = re.split(r"(?<=[.!?]) +", section["narration"].strip())
        waves = []
        for j, line in enumerate(chunks):
            waves.append(v.synth(line, int(os.getenv("JT_SEED", "42")) + i + j))
            waves.append(np.zeros(3600, "f"))
        sf.write(path, np.concatenate(waves), 24000)
        print("saved", path, flush=True)
