"""Run each pipeline entry point with import and CUDA evidence."""

import os, sys, runpy, json, time, importlib.util
from pathlib import Path

if sys.argv[1] == "-u":
    del sys.argv[1]
script = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
sys.path.insert(0, str(script.parent))
deny = {
    "torch",
    "torchaudio",
    "torchvision",
    "onnxruntime",
    "mediapipe",
    "tensorflow",
    "ctranslate2",
}


class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in deny:
            raise ModuleNotFoundError("Disabled inference backend " + fullname, name=fullname)


if importlib.util.find_spec("torch") is not None:
    raise RuntimeError("Unexpected PyTorch installation")
sys.meta_path.insert(0, Guard())
strict = os.getenv("JT_STRICT_ORIGINAL") == "1"
opened = set()
if strict:
    if os.getenv("JT_REQUIRE_ORIGINAL") != "1" or os.getenv("JT_LM_PRECISION") != "original":
        raise RuntimeError("Original checkpoints required")
    project = Path(__file__).resolve().parent
    revision = "JT_REVISION_PAGES" in os.environ
    cache = None
    if not revision:
        cache = (project / os.environ["REUSE_API"]).resolve()
        count = len(json.loads((cache / "script.json").read_text())["sections"])
        allowed = {str(cache / "script.json")} | {
            str(cache / "slides" / f"final_{i}.png") for i in range(count)
        }
    run_root = os.path.abspath(os.environ["RESULT_DIR"]) + os.sep

    def audit(event, args):
        if event != "open" or not isinstance(args[0], str):
            return
        path = os.path.abspath(args[0])
        if cache is not None and path.startswith(str(cache) + os.sep):
            if path not in allowed:
                raise RuntimeError("Unexpected cached file " + path)
            opened.add(os.path.relpath(path, cache))
        if path.startswith(str(project / "results") + os.sep) and not path.startswith(run_root):
            raise RuntimeError("Cross-run file " + path)
        if path.startswith(
            (
                str(project / "weights") + os.sep,
                str(project / "ditto-talkinghead/checkpoints") + os.sep,
            )
        ):
            if path.endswith(".npz") or "/tars8/" in path or "/qwen8/" in path:
                raise RuntimeError("Legacy/quantized weight " + path)
            opened.add(os.path.relpath(path, project))

    sys.addaudithook(audit)
    import safetensors

    safe_open_original = safetensors.safe_open

    def tracked_open(filename, *args, **kwargs):
        audit("open", (os.fspath(filename),))
        return safe_open_original(filename, *args, **kwargs)

    safetensors.safe_open = tracked_open
start = time.time()
model = script.name in (
    "jt_layout.py",
    "jt_asr.py",
    "jt_voice.py",
    "jt_alignment.py",
    "jt_verify_audio.py",
    "jt_vision.py",
    "jt_cursor.py",
    "inference.py",
    "jt_speaker.py",
    "jt_qwen.py",
)
runpy.run_path(str(script), run_name="__main__")
jt = sys.modules.get("jittor")
if model:
    if jt is None or not jt.flags.use_cuda:
        raise RuntimeError("Jittor CUDA required")
    jt.sync_all(True)
loaded = sorted(deny.intersection(sys.modules))
if loaded:
    raise RuntimeError(loaded)
record = dict(
    script=script.name,
    pid=os.getpid(),
    gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
    start=start,
    end=time.time(),
    jittor=jt.__version__ if jt else None,
    cuda=int(jt.flags.use_cuda) if jt else 0,
    blocked_backends_loaded=loaded,
    torch_installed=False,
)
record.update(
    lm_precision=os.getenv("JT_LM_PRECISION", "original"),
    require_original=os.getenv("JT_REQUIRE_ORIGINAL") == "1",
)
if strict:
    record.update(
        strict=True, files=sorted(opened), tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE")
    )
if "JT_REVISION_PAGES" in os.environ:
    record["pages"] = [i + 1 for i in json.loads(os.environ["JT_REVISION_PAGES"])]
if script.name == "inference.py":
    record["segment"] = Path(sys.argv[sys.argv.index("--output_path") + 1]).name
with open(os.environ["JT_AUDIT"], "a") as f:
    f.write(json.dumps(record) + "\n")
