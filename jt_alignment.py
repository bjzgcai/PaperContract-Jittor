from src.page_selection import selected_pages
from checkpoint_io import load_weights
import json
import os
from jt_ops import Net, attention, jt, nn, norm, np
import librosa
from pathlib import Path


class Aligner(Net):
    def __init__(self):
        super().__init__(
            load_weights(
                "weights/wav2vec2_fairseq_base_ls960_asr_ls960.pth", "weights/alignment.npz"
            ).items()
        )
        p = "encoder.transformer.pos_conv_embed.conv."
        w = self.w[p + "weight_v"]
        self.w[p + "weight"] = (
            w * self.w[p + "weight_g"] / (w * w).sum([0, 1], keepdims=True).sqrt()
        )

    def logits(self, a):
        x = jt.array(a.reshape(1, -1, 1))
        for i, stride in enumerate([5, 2, 2, 2, 2, 2, 2]):
            p = f"feature_extractor.conv_layers.{i}."
            x = self.cv(x, p + "conv", stride, pad=0)
            if i == 0:
                x = (
                    norm(x.transpose(1, 2)).transpose(1, 2) * self.w[p + "layer_norm.weight"]
                    + self.w[p + "layer_norm.bias"]
                )
            x = nn.gelu(x)
        p = "encoder.feature_projection."
        x = self.lin(self.ln(x, p + "layer_norm"), p + "projection")
        p = "encoder.transformer."
        x = self.ln(
            x + nn.gelu(self.cv(x, p + "pos_conv_embed.conv", groups=16)[:, :-1]), p + "layer_norm"
        )
        for i in range(12):
            k = p + f"layers.{i}."
            q, vkey, v = [self.lin(x, k + "attention." + s + "_proj") for s in "qkv"]
            x = self.ln(
                x + self.lin(attention(q, vkey, v, 12), k + "attention.out_proj"), k + "layer_norm"
            )
            h = nn.gelu(self.lin(x, k + "feed_forward.intermediate_dense"))
            x = self.ln(x + self.lin(h, k + "feed_forward.output_dense"), k + "final_layer_norm")
        return nn.log_softmax(
            jt.concat([self.lin(x, "aux")[..., :1], self.lin(x, "aux")[..., 4:]], -1), dim=-1
        ).numpy()[0]

    def words(self, path, text):
        a, _ = librosa.load(path, sr=16000)
        pred = self.logits(a)
        labels = "-|ETAONIHSRDLUMWCFGYPBVK'XJQZ"
        tokens = text.split()
        chars = []
        groups = []
        for i, t in enumerate(tokens):
            for c in t.upper():
                if c in labels[2:]:
                    chars.append(labels.index(c))
                    groups.append(i)
            if i < len(tokens) - 1:
                chars.append(1)
                groups.append(-1)
        states = np.zeros(2 * len(chars) + 1, int)
        states[1::2] = chars
        vals = np.full(len(states), -np.inf)
        vals[0] = 0
        skip = np.r_[False, False, states[2:] != states[:-2]]
        pathsteps = []
        for p in pred:
            opts = np.stack(
                [vals, np.r_[-np.inf, vals[:-1]], np.where(skip, np.roll(vals, 2), -np.inf)]
            )
            pathsteps.append(opts.argmax(0))
            vals = opts.max(0) + p[states]
        j = len(vals) - 2 + vals[-2:].argmax()
        assert np.isfinite(vals[j])
        frames = [[] for t in tokens]
        for f in reversed(range(len(pred))):
            if j % 2 and groups[j // 2] >= 0:
                frames[groups[j // 2]].append(f)
            j -= pathsteps[f][j]
        ends = np.array([max(fs) + 1 if fs else np.nan for fs in frames])
        idx = np.flatnonzero(np.isfinite(ends))
        ends = np.interp(np.arange(len(tokens)), idx, ends[idx])
        words = [
            dict(
                text=t,
                start=round((min(fs) if fs else ends[i - 1] if i else 0) * 0.02, 3),
                end=round(ends[i] * 0.02, 3),
            )
            for i, (t, fs) in enumerate(zip(tokens, frames))
        ]
        import itertools

        raw = "".join(labels[j] for j, _ in itertools.groupby(pred.argmax(1)) if j).replace(
            "|", " "
        )
        return dict(words=words, ctc=raw, duration=len(a) / 16000)


if __name__ == "__main__":
    root = Path(os.environ["JT_RESULT"])
    align = Aligner()
    sections = json.loads((root / "script.json").read_text())["sections"]
    for i in selected_pages(len(sections)):
        s = sections[i]
        f = root / "speech" / f"{i}.wav"
        if not f.exists():
            raise FileNotFoundError(f)

        result = align.words(str(f), s["narration"])
        print("Aligned slide", i + 1, flush=True)
        (root / f"words_{i}.json").write_text(json.dumps(result, indent=2))
