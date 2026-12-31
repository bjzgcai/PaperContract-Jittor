import json
import os
from src.models.jt_ops import Net, attention, jt, nn, np
from src.models.ct import readct
from tokenizers import Tokenizer
import librosa


class Whisper(Net):
    def __init__(self, base="weights/asr2"):
        self.tok = Tokenizer.from_file(base + "/tokenizer.json")
        self.cfg = json.load(open(base + "/config.json"))
        super().__init__(
            (k.replace("/", ".").replace(".gamma", ".weight").replace(".beta", ".bias"), v)
            for k, v in readct(base + "/model.bin")
        )

    def encode(self, path):
        audio, _ = librosa.load(path, sr=16000)
        if len(audio) > 480000:
            raise ValueError("Whisper chunk exceeds 30 seconds")
        a = np.pad(audio, (0, 480000 - len(audio)))
        m = librosa.feature.melspectrogram(
            y=a,
            sr=16000,
            n_fft=400,
            hop_length=160,
            n_mels=self.w["encoder.conv1.weight"].shape[1],
            pad_mode="reflect",
        )[:, :-1]
        m = np.log10(m.clip(1e-10))
        x = jt.array(((np.maximum(m, m.max() - 8) + 4) / 4).T[None].copy())
        x = nn.gelu(self.cv(x, "encoder.conv1"))
        x = nn.gelu(self.cv(x, "encoder.conv2", 2)) + self.w["encoder.position_encodings.encodings"]
        for i in range(32):
            x = self.block(x, "encoder.layer_" + str(i) + ".", None, None)
            x.sync()
        return self.ln(x, "encoder.layer_norm")

    def block(self, x, p, kv, cache):
        a = p + "self_attention."
        q, k, v = self.lin(self.ln(x, a + "layer_norm"), a + "linear_0").chunk(3, -1)
        if cache is not None:
            if p in cache:
                k = jt.concat([cache[p][0], k], 1)
                v = jt.concat([cache[p][1], v], 1)
            cache[p] = (k, v)
        x = x + self.lin(attention(q, k, v, 20), a + "linear_1")
        if kv is not None:
            a = p + "attention."
            q = self.lin(self.ln(x, a + "layer_norm"), a + "linear_0")
            x = x + self.lin(attention(q, *kv, 20), a + "linear_2")
        a = p + "ffn."
        return x + self.lin(
            nn.gelu(self.lin(self.ln(x, a + "layer_norm"), a + "linear_0")), a + "linear_1"
        )

    def transcribe(self, path):
        context = self.encode(path)

        kv = [
            self.lin(context, f"decoder.layer_{i}.attention.linear_1").chunk(2, -1)
            for i in range(32)
        ]
        emb = self.w["decoder.embeddings.weight"]
        ids = [
            self.tok.token_to_id("<|" + s + "|>")
            for s in ["startoftranscript", "en", "transcribe", "notimestamps"]
        ]
        cache = {}
        for n in range(200):
            x = (emb[ids[n]] + self.w["decoder.position_encodings.encodings"][n]).reshape(1, 1, -1)
            for i in range(32):
                x = self.block(x, f"decoder.layer_{i}.", kv[i], cache)
            scores = nn.linear(self.ln(x, "decoder.layer_norm"), emb).numpy().flatten()
            if n < 3:
                continue
            scores[50258:] = -np.inf
            scores[self.cfg["suppress_ids"]] = -np.inf
            if n == 3:
                scores[self.cfg["suppress_ids_begin"]] = -np.inf
            token = int(scores.argmax())
            if token == 50257:
                break
            ids.append(token)

        return self.tok.decode(ids[4:]).strip()


if __name__ == "__main__":
    text = Whisper().transcribe(os.environ["JT_REF_AUDIO"])
    if not text:
        raise ValueError("No reference speech recognized")
    if text:
        open(os.path.join(os.environ["JT_RESULT"], "reference.txt"), "w").write(text)
