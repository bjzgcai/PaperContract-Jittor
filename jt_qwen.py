"""Local Qwen2.5-7B-Instruct using the Jittor GQA decoder with original or INT8 weights."""

from jt_cursor import Cursor
from jt_ops import jt, nn, np


class Qwen(Cursor):
    def __init__(self):
        super().__init__("qwen")
        if self.original:
            self.head = self.w.tensors["lm_head.weight"]
            return
        self.head = jt.array(self.read("lm_head.weight")).sync()
        self.output_scale = jt.array(self.read("lm_head.weight.scale").ravel()).sync()

    def logits(self, x):
        # Keep vocabulary projection in chunks to bound temporary GPU buffers.
        chunks = []
        if self.original:
            for i in range(0, len(self.head), 16384):
                w = jt.array(self.head[i : i + 16384].astype("f", copy=False))
                chunks.append(nn.linear(x, w).sync())
            return jt.concat(chunks, 1).numpy()[0]
        for i in range(0, len(self.output_scale), 16384):
            w = self.head[i : i + 16384]
            chunks.append((nn.linear(x, w.float()) * self.output_scale[i : i + 16384]).sync())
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
