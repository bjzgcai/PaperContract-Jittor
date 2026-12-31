from checkpoint_io import load_weights
from jt_ops import Net, jt, nn, np
import librosa


class Speaker(Net):
    def __init__(self):
        super().__init__(
            load_weights("weights/embedding_model.ckpt", "weights/speaker.npz").items()
        )

    def bn(self, x, p):
        return (x - self.w[p + ".running_mean"]) / (
            self.w[p + ".running_var"] + 1e-5
        ).sqrt() * self.w[p + ".weight"] + self.w[p + ".bias"]

    def tdnn(self, x, p, d=1):
        w = self.w[p + ".conv.conv.weight"]
        n = w.shape[-1] // 2 * d
        if n:
            t = x.shape[1]
            idx = np.pad(np.arange(t, dtype="i"), (n, n), mode="reflect")
            x = x[:, jt.array(idx)]
        y = (
            nn.conv2d(
                x.transpose(1, 2).unsqueeze(2),
                w.unsqueeze(2),
                self.w[p + ".conv.conv.bias"],
                dilation=(1, d),
            )
            .squeeze(2)
            .transpose(1, 2)
        )
        return self.bn(nn.relu(y), p + ".norm.norm")

    def embed(self, file):
        a, _ = librosa.load(file, sr=16000)
        power = np.abs(librosa.stft(a, n_fft=400, hop_length=160, window="hamming")) ** 2
        fb = librosa.filters.mel(sr=16000, n_fft=400, n_mels=80, htk=True, norm=None)
        db = librosa.power_to_db(fb @ power, top_db=80)
        x = jt.array((db - db.mean(1, keepdims=True)).T[None].copy())
        x = self.tdnn(x, "blocks.0")
        outs = []
        for i in (1, 2, 3):
            p = f"blocks.{i}."
            a = self.tdnn(x, p + "tdnn1").chunk(8, 2)
            y = [a[0]]
            for j in range(1, 8):
                y.append(
                    self.tdnn(
                        a[j] if j == 1 else a[j] + y[-1], p + f"res2net_block.blocks.{j - 1}", i + 1
                    )
                )
            h = self.tdnn(jt.concat(y, 2), p + "tdnn2")
            s = self.cv(
                nn.relu(self.cv(h.mean(1, keepdims=True), p + "se_block.conv1.conv")),
                p + "se_block.conv2.conv",
            ).sigmoid()
            x = x + s * h
            outs.append(x)
        x = self.tdnn(jt.concat(outs, 2), "mfa")
        mu = x.mean(1, keepdims=True)
        std = jt.maximum(((x - mu) ** 2).mean(1, keepdims=True), 1e-12).sqrt()
        h = jt.concat([x, mu.expand(x.shape), std.expand(x.shape)], 2)
        w = nn.softmax(self.cv(self.tdnn(h, "asp.tdnn").tanh(), "asp.conv.conv"), dim=1)
        mu = (w * x).sum(1, keepdims=True)
        std = jt.maximum((w * (x - mu) ** 2).sum(1, keepdims=True), 1e-12).sqrt()
        y = self.cv(self.bn(jt.concat([mu, std], 2), "asp_bn.norm"), "fc.conv").numpy().ravel()
        return y / np.linalg.norm(y)

    def compute_similarity(self, a, b):
        return float(self.embed(a) @ self.embed(b))
