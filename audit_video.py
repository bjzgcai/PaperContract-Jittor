import json, subprocess, sys, hashlib, statistics
from pathlib import Path
import numpy as np
import soundfile as sf
from importlib.util import find_spec

root = Path(sys.argv[1])


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def probe(f):
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)]
    return json.loads(subprocess.check_output(cmd))["streams"]


def run():
    try:
        installed = find_spec("torch") is not None
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        installed = False
    if installed:
        raise RuntimeError("PyTorch installed")
    script = json.loads((root / "script.json").read_text())
    sections = script["sections"]
    layout = json.loads((root / "pdf_content/layout.json").read_text())
    timelines = json.loads((root / "timeline.json").read_text())
    verified = json.loads((root / "speech_verify.json").read_text())
    assert len(timelines) == len(verified) == len(sections)
    final = root / "final.mp4"
    vid, aud = probe(final)
    assert vid["codec_name"] == "h264" and aud["codec_name"] == "aac"
    assert int(vid["nb_frames"]) == sum(t["frames"] for t in timelines)
    assert abs(float(vid["duration"]) - float(aud["duration"])) < 0.04
    subprocess.run(
        ["ffmpeg", "-nostdin", "-xerror", "-v", "error", "-i", str(final), "-f", "null", "-"],
        check=True,
    )
    rows = []
    for i, s in enumerate(sections):
        words = json.loads((root / f"words_{i}.json").read_text())
        spans = json.loads((root / f"cursor_{i}.json").read_text())
        wav, sr = sf.read(root / "speech" / f"{i}.wav")
        v, a = probe(root / "heads" / f"{i}.mp4")
        assert abs(float(v["duration"]) - len(wav) / sr) < 0.08
        assert np.isfinite(wav).all() and wav.std() > 0.001
        assert all(0 <= p["start"] <= p["end"] <= len(wav) / sr + 0.021 for p in words["words"])
        assert all(0 <= z <= 1000 for s in spans for z in s["xy"])
        assert " ".join(x["text"] for x in spans) == " ".join(s["narration"].split())
        rows.append(
            dict(
                page=i + 1,
                title=s["chapter"],
                seconds=len(wav) / sr,
                words=len(words["words"]),
                cursor_points=len(spans),
                asr_similarity=verified[i]["token_similarity"],
                slide_sha256=digest(root / "slides" / f"final_{i}.png"),
            )
        )
    report = dict(
        title=script["title"],
        pdf_pages=len(layout),
        slides=len(rows),
        frames=int(vid["nb_frames"]),
        video_seconds=float(vid["duration"]),
        audio_seconds=float(aud["duration"]),
        size=[vid["width"], vid["height"]],
        sha256=digest(final),
        mean_asr_similarity=statistics.mean(x["asr_similarity"] for x in rows),
        cursor_points=sum(x["cursor_points"] for x in rows),
        words=sum(x["words"] for x in rows),
        decoded=True,
        torch_installed=False,
    )
    print(report)
    report["details"] = rows
    (root / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run()
