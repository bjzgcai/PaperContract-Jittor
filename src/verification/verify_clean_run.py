"""Check a completed run with JT_AUDIT enabled, without importing any model."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path


def require(test, label):
    if not test:
        raise RuntimeError(label)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_preflight(records, paths):
    """A logged download check must precede inference and match the manifest."""
    rows = [r for r in records if r["script"] == "download_models.py"]
    if not rows:
        return 0
    require(len(rows) == 1 and rows[0] is records[0], "Unexpected weight preflight")
    row = rows[0]
    require(row["strict"] and set(row["files"]) == paths, "Preflight file mismatch")
    require(row["end"] <= records[-1]["start"], "Preflight overlaps generation")
    return 1


def verify(root, cache, log):
    require(find_spec("torch") is None, "torch is installed")
    records = [json.loads(line) for line in (root / "runtime.jsonl").read_text().splitlines()]
    by_name = Counter(r["script"] for r in records)
    model_scripts = "jt_layout.py jt_asr.py jt_voice.py jt_alignment.py jt_verify_audio.py jt_vision.py jt_cursor.py".split()
    report = json.loads((root / "verification.json").read_text())
    n = report["slides"]
    expected = Counter(
        model_scripts + ["inference.py"] * n + ["jt_render.py", "audit_video.py", "video_gen.py"]
    )
    manifest = json.loads((Path(__file__).resolve().parents[2] / "models.lock.json").read_text())
    paths = {item["path"] for item in manifest if not item["optional"]}
    if check_preflight(records, paths):
        expected["download_models.py"] = 1
    require(by_name == expected, str((by_name, expected)))
    require(records[-1]["script"] == "video_gen.py", "Incomplete parent")
    launch = records[-1]["start"]
    heads = set()
    for r in records:
        require(not r["blocked_backends_loaded"] and not r["torch_installed"], r["script"])
        if r["script"] in model_scripts + ["inference.py"]:
            require(r["jittor"] and r["cuda"] == 1, r["script"])
        if r["script"] == "inference.py":
            heads.add(r["segment"])
    require(heads == {f"{i}.part.mp4" for i in range(n)}, "Missing/duplicate portrait")
    cached = ["script.json"] + [f"slides/final_{i}.png" for i in range(n)]
    for f in cached:
        require(digest(cache / f) == digest(root / f), f)
    args = json.loads((root / "video_gen.py/args.json").read_text())
    require(not args.get("resume") and not args.get("ref_text"), "Resume or cached reference")
    outputs = [
        "pdf_content/layout.json",
        "pdf_content/paper.md",
        "reference.txt",
        "speech_verify.json",
        "final.mp4",
    ]
    outputs.extend(
        p.format(i)
        for i in range(n)
        for p in (
            "speech/{}.wav",
            "words_{}.json",
            "vision_{}.npy",
            "cursor_{}.json",
            "heads/{}.mp4",
            "render/{}.mp4",
        )
    )
    for path in outputs:
        stat = (root / path).stat()
        require(stat.st_mtime >= launch - 2 and stat.st_size > 0, path)
    data = log.read_text(errors="replace")
    require(data.count("Ditto parallel compiler: 0") == n, "compiler status")
    require(data.count("Jittor inference complete") == n, "inference count")
    for bad in (
        "Caught segfault",
        "Segfault, exit",
        "Unable to alloc",
        "Traceback (most recent call last)",
        "Retrying Ditto",
        "CUDA out of memory",
    ):
        require(bad not in data, bad)
    require(
        digest(root / "final.mp4") == report["sha256"] and report["decoded"], "output integrity"
    )
    report.update(
        model_processes=len(model_scripts) + n,
        all_model_processes_jittor_cuda=True,
        torch_installed=False,
        ditto_parallel_compiler=0,
        head_processes=n,
        elapsed_seconds=round(records[-1]["end"] - launch, 2),
        local_outputs_checked=len(outputs),
        api_cache_files=cached,
        runtime=records,
        log_sha256=digest(log),
    )
    (root / "clean_run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        "PASS",
        n,
        "pages",
        len(outputs),
        "local outputs",
        report["elapsed_seconds"],
        "seconds",
        report["sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "cache", "log"):
        parser.add_argument(key, type=Path)
    verify(**vars(parser.parse_args()))
