from src.page_selection import selected_pages
from jt_vision import rms, rotate
import json
import os
from jt_ops import jt, nn, np
from pathlib import Path
from tokenizers import Tokenizer


class Cursor:
    def __init__(self, model="tars"):
        self.t = Tokenizer.from_file(f"weights/{model}/tokenizer.json")
        self.base = Path("weights") / (model + "8")
        mode = os.getenv("JT_LM_PRECISION", "original")
        if mode not in ("original", "int8"):
            raise ValueError("JT_LM_PRECISION must be original or int8")
        self.original = mode == "original"
        if self.original:
            from native_linear import Original

            self.w = Original(model)
            self.emb = self.w.tensors["model.embed_tokens.weight"]
        else:
            if not self.base.is_dir():
                raise FileNotFoundError("Run ./jittor-python quantize.py " + model)
            self.w = {}
            for f in sorted(self.base.glob("model.layers.*.npy")):
                self.w[f.name[:-4]] = jt.array(np.load(f)).sync()
            self.w["model.norm.weight"] = jt.array(self.read("model.norm.weight"))
            self.emb = self.read("model.embed_tokens.weight")
            self.scale = self.read("model.embed_tokens.weight.scale")
        if model != "tars":
            return
        self.allowed = "0123456789,)"
        idx = [self.t.token_to_id(c) for c in self.allowed]
        if self.original:
            self.head = jt.array(self.w.tensors["lm_head.weight"][idx].astype("f"))
        else:
            self.head = jt.array(
                self.read("lm_head.weight")[idx] * self.read("lm_head.weight.scale")[idx]
            )

    def read(self, k):
        return np.asarray(np.load(self.base / (k + ".npy"), mmap_mode="r"))

    def embed(self, ids):
        if self.original:
            return jt.array(self.emb[ids].astype("f"))
        return jt.array(self.emb[ids] * self.scale[ids])

    def lin(self, x, p):
        w = self.w[p + ".weight"]
        if self.original:
            return nn.linear(x, w, self.w.get(p + ".bias", None))
        h = nn.linear(x.float16(), (w.float() * self.w[p + ".weight.scale"]).float16()).float()
        return h + self.w.get(p + ".bias", 0)

    def step(self, x, pos, cache):
        n = x.shape[0]
        idx = np.repeat([0, 1, 2], [16, 24, 24])
        phase = pos[:, idx] * (1000000 ** (-np.arange(64) / 64))
        a = jt.array(np.tile(phase, (1, 2)).astype("f")).reshape(n, 1, 128)
        c, s = a.cos(), a.sin()
        offset = cache[0][0].shape[0] if cache else 0
        mask = jt.array(np.triu(np.full((n, n + offset), -1e6, "f"), k=1 + offset)) if n > 1 else 0
        for i in range(28):
            p = f"model.layers.{i}."
            h = rms(x, self.w[p + "input_layernorm.weight"])
            q, k, v = [
                self.lin(h, p + "self_attn." + j + "_proj").reshape(n, -1, 128) for j in "qkv"
            ]
            q, k = rotate(q, c, s), rotate(k, c, s)
            if i in cache:
                k = jt.concat([cache[i][0], k], 0)
                v = jt.concat([cache[i][1], v], 0)
            cache[i] = k, v
            q = q.reshape(n, 4, 7, 128).permute(1, 2, 0, 3).reshape(4, 7 * n, 128)
            att = (q @ k.permute(1, 2, 0)).reshape(4, 7, n, -1) / 128**0.5
            h = nn.softmax(att + mask, dim=-1).reshape(4, 7 * n, -1) @ v.permute(1, 0, 2)
            h = h.reshape(4, 7, n, 128).permute(2, 0, 1, 3).reshape(n, 3584)
            x = x + self.lin(h, p + "self_attn.o_proj")
            h = rms(x, self.w[p + "post_attention_layernorm.weight"])
            x = (
                x
                + self.lin(
                    nn.silu(self.lin(h, p + "mlp.gate_proj")) * self.lin(h, p + "mlp.up_proj"),
                    p + "mlp.down_proj",
                )
            ).sync()
        return self.logits(rms(x[-1:], self.w["model.norm.weight"]))

    def logits(self, x):
        return nn.linear(x, self.head).numpy()[0]

    def begin(self, image):
        ids = self.t.encode(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|>",
            add_special_tokens=False,
        ).ids
        n = len(ids)
        pos = np.column_stack([np.zeros(720), np.arange(720) // 36, np.arange(720) % 36]) + n
        pos = np.vstack([np.tile(np.arange(n)[:, None], (1, 3)), pos])
        self.cache = {}
        self.step(jt.concat([self.embed(ids), jt.array(image)], 0), pos, self.cache)
        self.start = n + 36

    def predict(self, line):
        prompt = (
            "<|vision_end|>You are a GUI agent. You are given a task and your action history, with screenshots. "
            "You must to perform the next action to complete the task.\n\n## Output Format\n\n"
            "Action: click(point='<point>x y</point>')\n\n## Action Space\nclick(point='<point>x y</point>')\n\n"
            "## User Instruction "
            + line
            + "<|im_end|>\n<|im_start|>assistant\nAction: click(start_box='("
        )
        ids = self.t.encode(prompt, add_special_tokens=False).ids
        pos = self.start
        cache = self.cache.copy()
        response = ""
        for j in range(9):
            score = self.step(
                self.embed(ids), np.tile(np.arange(pos, pos + len(ids))[:, None], (1, 3)), cache
            )
            assert np.isfinite(score).all()
            part = response.split(",")[-1]
            sep = ")" if "," in response else ","
            allowed = (
                "0123456789"
                if not part
                else (sep if len(part) >= 3 or part == "0" else "0123456789" + sep)
            )
            char = max(allowed, key=lambda a: score[self.allowed.index(a)])
            if char == ")":
                return list(map(int, response.split(",")))
            pos += len(ids)
            ids = [self.t.token_to_id(char)]
            response += char
        raise ValueError(response)


if __name__ == "__main__":
    root = Path(os.environ["JT_RESULT"])
    net = Cursor()
    sections = json.loads((root / "script.json").read_text())["sections"]
    for i in selected_pages(len(sections)):
        f = root / f"cursor_{i}.json"
        if f.exists():
            continue
        net.begin(np.load(root / f"vision_{i}.npy"))
        print("Locating pointers for slide", i + 1, flush=True)
        words = json.loads((root / f"words_{i}.json").read_text())["words"]
        spans = []
        start = 0
        for j, w in enumerate(words):
            if j == len(words) - 1 or (j - start >= 3 and w["text"][-1] in ",.!?;:"):
                text = " ".join(k["text"] for k in words[start : j + 1])
                xy = net.predict(text)
                spans.append(dict(text=text, start=words[start]["start"], end=w["end"], xy=xy))

                start = j + 1
        f.write_text(json.dumps(spans, indent=2))
        jt.gc()
