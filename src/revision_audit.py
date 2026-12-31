"""Verify a revision independently of file modification times."""

from pathlib import Path
import json, subprocess
from importlib.util import find_spec
from src.verification.verify_clean_run import require, digest
from src.revision import read, write, ARTIFACTS, PROJECT


def packets(root):
    hashes = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_entries",
            "packet=data_hash",
            "-show_data_hash",
            "sha256",
            "-of",
            "csv=p=0",
            root / "final.mp4",
        ],
        text=True,
    ).splitlines()
    frames = []
    offset = 0
    for i, row in enumerate(read(root / "timeline.json")):
        require(
            row["index"] == i and abs(row["start"] - offset / 25) < 1e-5, "Inconsistent timeline"
        )
        end = offset + row["frames"]
        frames.append(hashes[offset:end])
        offset = end
    require(
        len(hashes) == offset and all(x.startswith("SHA256:") for x in hashes),
        "Missing packet digests",
    )
    return frames


def verify_revision(source, target):
    require(find_spec("torch") is None, "PyTorch installed")
    meta = read(target / "revision_plan.json")
    changed = meta["regenerated_pages"]
    before = read(source / "verification.json")
    after = read(target / "verification.json")
    require(
        before["sha256"] == meta["source_sha256"] == digest(source / "final.mp4"), "Source modified"
    )
    require(
        after["decoded"] and after["sha256"] == digest(target / "final.mp4"), "Output integrity"
    )
    require(
        read(source / "script.json") == read(target / "script.source.json"),
        "Source script modified",
    )
    for name, entry in meta["reused"].items():
        require(digest(source / entry["source"]) == entry["sha256"] == digest(target / name), name)
    original = read(source / "script.json")["sections"]
    updated = read(target / "script.json")["sections"]
    old_rows = read(source / "speech_verify.json")
    new_rows = read(target / "speech_verify.json")
    src = packets(source)
    dst = packets(target)
    import soundfile as sf

    def pcm(root, frames):
        with sf.SoundFile(root / "render/all.wav") as wav:
            require(
                wav.samplerate == 24000
                and wav.channels == 1
                and len(wav) == sum(map(len, frames)) * 960,
                "Audio timeline mismatch",
            )
            return [bytes(wav.buffer_read(len(chunk) * 960, dtype="int16")) for chunk in frames]

    old_pcm, new_pcm = pcm(source, src), pcm(target, dst)
    preserved = []
    edits = []
    rows = []
    for i, prev in enumerate(meta["source_page_for_target"]):
        page = i + 1
        if page not in changed["render"]:
            require(prev and dst[i] == src[prev - 1], f"Video packet mismatch at page {page}")
            require(old_pcm[prev - 1] == new_pcm[i], f"PCM mismatch at page {page}")
            preserved.append(page)
        if page not in changed["speech"]:
            require(new_rows[i] == dict(old_rows[prev - 1], slide=i), "Unexpected ASR replacement")
        require(new_rows[i]["narration"] == updated[i]["narration"], "Stale transcript")
        words = read(target / f"words_{i}.json")["words"]
        require(
            " ".join(w["text"] for w in words) == " ".join(updated[i]["narration"].split()),
            "Stale alignment",
        )
        outputs = {}
        for kind, pattern in ARTIFACTS.items():
            name = pattern.format(i)
            require((name in meta["reused"]) == (page not in changed[kind]), name)
            outputs[kind] = digest(target / name)
        if prev and original[prev - 1]["narration"] != updated[i]["narration"]:
            edits.append(dict(page=page, previous=original[prev - 1]["narration"], **new_rows[i]))
            require(page in changed["speech"] and page in changed["render"], "Stale audio")
            require(
                outputs["speech"] != digest(source / f"speech/{prev - 1}.wav"), "Unchanged audio"
            )
        rows.append(dict(page=page, source_page=prev, frames=len(dst[i]), sha256=outputs))
    logs = [json.loads(s) for s in (target / "runtime.jsonl").read_text().splitlines()]
    required = {
        "jt_voice.py": ("speech", ["weights/f5/", "weights/vocos/"]),
        "jt_alignment.py": ("alignment", ["weights/wav2vec2_"]),
        "jt_verify_audio.py": ("speech", ["weights/asr3/"]),
        "jt_vision.py": ("vision", ["weights/tars/"]),
        "jt_cursor.py": ("cursor", ["weights/tars/"]),
        "inference.py": ("head", ["ditto-talkinghead/checkpoints/"]),
    }
    locked = [entry for entry in read(PROJECT / "models.lock.json") if not entry["optional"]]
    verified = [
        s[3:] for s in (target / "preflight.log").read_text().splitlines() if s.startswith("OK ")
    ]
    require(verified == [r["path"] for r in locked], "Incomplete weight check")
    expected = [
        (name, changed[stage])
        for name, (stage, _) in required.items()
        if changed[stage] and stage != "head"
    ]
    expected += [("inference.py", [i]) for i in changed["head"]]
    expected += [("jt_render.py", changed["render"]), ("audit_video.py", [])]
    require([(r["script"], r["pages"]) for r in logs] == expected, "Unexpected worker or page list")
    for r in logs:
        require(
            r["strict"]
            and not r["torch_installed"]
            and not r["blocked_backends_loaded"]
            and r["require_original"]
            and r["tf32_override"] == "0"
            and r["lm_precision"] == "original",
            "Invalid environment",
        )
        if r["script"] not in required:
            continue
        require(r["jittor"] and r["cuda"] == 1, r["script"])
        prefixes = tuple(required[r["script"]][1])
        weights = {
            x
            for x in verified
            if x.startswith(prefixes) and x.endswith((".pth", ".onnx", ".safetensors", ".bin"))
        }
        require(
            weights and weights <= set(r["files"]), f"Missing original weights for {r['script']}"
        )
    baseline = None
    if (source / "original_run.json").exists():
        record = read(source / "original_run.json")
        require(
            record["sha256"] == before["sha256"]
            and record["manifest_sha256"] == digest(PROJECT / "models.lock.json")
            and record["all_model_processes_jittor_cuda"]
            and record["precision"] == "original"
            and not record["torch_installed"]
            and not record["quantization"]
            and not record["legacy_npz_fallback"]
            and record["tf32_override"] == 0,
            "Source model evidence mismatch",
        )
        baseline = {
            k: record[k]
            for k in (
                "model_processes",
                "all_model_processes_jittor_cuda",
                "manifest_sha256",
                "precision",
                "torch_installed",
                "quantization",
                "legacy_npz_fallback",
                "tf32_override",
            )
        }
    summary = dict(
        source_model_evidence=baseline,
        all_model_processes_jittor_cuda=True,
        precision="original",
        source_sha256=before["sha256"],
        sha256=after["sha256"],
        source_seconds=before["video_seconds"],
        video_seconds=after["video_seconds"],
        audio_seconds=after["audio_seconds"],
        frames=after["frames"],
        slides=len(dst),
        reused_video_pages=preserved,
        reused_video_packets=sum(len(dst[p - 1]) for p in preserved),
        regenerated_pages=changed,
        reused_files=len(meta["reused"]),
        original_files_verified=len(verified),
        model_processes=len(logs) - 2,
        torch_installed=False,
        quantization=False,
        legacy_fallback=False,
        decoded=True,
        reused_pcm_pages=preserved,
        narration_edits=edits,
        runtime=logs,
        details=rows,
    )
    write(target / "revision_report.json", summary)
    print("PASS", len(preserved), "reused video pages,", len(meta["reused"]), "identical artifacts")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    verify_revision(args.source, args.target)
