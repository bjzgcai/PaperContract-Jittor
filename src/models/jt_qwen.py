"""Local Qwen2.5-7B-Instruct using the Jittor GQA decoder with official weights."""

from src.models.jt_cursor import Cursor
from src.models.jt_ops import jt, nn, np


class Qwen(Cursor):
    def __init__(self):
        super().__init__("qwen")
        self.head = self.w.tensors["lm_head.weight"]

    def logits(self, x):
        chunks = []
        for i in range(0, len(self.head), 16384):
            w = jt.array(self.head[i : i + 16384].astype("f", copy=False))
            chunks.append(nn.linear(x, w).sync())
        return jt.concat(chunks, 1).numpy()[0]

    def generate(self, user, system="You are a helpful assistant.", limit=8192):
        prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.t.encode(prompt, add_special_tokens=False).ids
        if len(ids) >= 32768:
            raise ValueError("Qwen2.5 input exceeds its 32768-token context")
        cache = {}

        def forward(chunk, offset):
            pos = np.tile(np.arange(offset, offset + len(chunk))[:, None], (1, 3))
            return self.step(self.embed(chunk), pos, cache)

        for i in range(0, len(ids), 128):
            scores = forward(ids[i : i + 128], i)
        result = []
        for i in range(min(limit, 32768 - len(ids))):
            assert np.isfinite(scores).all()
            token = int(scores.argmax())
            if token in (151643, 151645):
                break
            result.append(token)
            scores = forward([token], len(ids) + i)
        return self.t.decode(result)
