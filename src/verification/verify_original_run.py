"""Audit a full cached-script run with original weights after run.sh exits."""

from pathlib import Path
import argparse, json
from src.verification.verify_clean_run import verify, require, digest
from src.models.ct import readct


def audit(root, cache, log, preflight):
    verify(root, cache, log)
    report = json.loads((root / "clean_run.json").read_text())
    n = report["slides"]
    require(n > 0 and report["model_processes"] == n + 7, "incorrect process count")
    args = json.loads((root / "video_gen.py/args.json").read_text())
    locked = [
        i for i in json.loads(Path("models.lock.json").read_text()) if not i["optional"]
    ]
    files = {i["path"] for i in locked}
    checked = preflight.read_text().splitlines()
    require(
        [f"OK {i['path']}" for i in locked]
        == [s for s in checked if s.startswith("OK ")],
        "bad preflight",
    )
    require(f"Verified {len(locked)} original files" in checked, "incomplete preflight")
    patterns = {
        "jt_layout.py": ["weights/layout/"],
        "jt_asr.py": ["weights/asr2/"],
        "jt_verify_audio.py": ["weights/asr3/"],
        "jt_voice.py": ["weights/f5/", "weights/vocos/"],
        "jt_alignment.py": ["weights/wav2vec2_"],
        "jt_vision.py": ["weights/tars/"],
        "jt_cursor.py": ["weights/tars/"],
        "inference.py": ["ditto-talkinghead/checkpoints/"],
    }
    for r in report["runtime"]:
        name = r["script"]
        require(
            r["strict"]
            and r["lm_precision"] == "original"
            and r["require_original"]
            and r["tf32_override"] == "0",
            name,
        )
        used = set(r["files"])
        require(
            not any(x.endswith(".npz") or "tars8/" in x or "qwen8/" in x for x in used),
            name,
        )
        if name in patterns:
            expected = {
                x
                for x in files
                if x.startswith(tuple(patterns[name]))
                and x.endswith((".safetensors", ".pth", ".bin", ".onnx"))
            }
            require(expected and expected <= used, (name, expected - used))
        elif name == "video_gen.py":
            require(used == set(report["api_cache_files"]), ("cache", used))
    text = log.read_text(errors="replace")
    require(
        "Legacy NPZ:" not in text
        and "Official safetensors tars stream True dtypes ['float32']" in text,
        "weight format",
    )
    require(
        text.count("Original checkpoint:") == n * 6 + 2,
        "expected six Ditto models per slide plus Vocos and Wav2Vec2",
    )
    for version in (2, 3):
        require(
            {str(x.dtype) for _, x in readct(f"weights/asr{version}/model.bin")}
            == {"float16"},
            "Whisper dtype",
        )
    report.update(
        precision="original",
        quantization=False,
        legacy_npz_fallback=False,
        tf32_override=0,
        ui_tars="FP32 streamed",
        whisper="Systran large-v2/v3 FP16 source, FP32 compute",
        model_manifest=locked,
        manifest_sha256=digest(Path("models.lock.json")),
        inputs={
            name: digest(Path(args[name]))
            for name in ("paper_pdf", "ref_img", "ref_audio")
        },
        cache_sha256={n: digest(cache / n) for n in report["api_cache_files"]},
    )
    (root / "original_run.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print(
        f"PASS original precision, {n + 7} Jittor CUDA processes, {len(locked)} verified files"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "log", "preflight"):
        parser.add_argument(key, type=Path)
    audit(**vars(parser.parse_args()))
