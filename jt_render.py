"""Encode narrated slides, the predicted pointer and the synchronized presenter."""

from pathlib import Path
import math, subprocess, json, textwrap, sys, time
import numpy as np
import soundfile as sf


def stamp(t):
    cs = round(100 * t)
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def encode(root, i, count, chapter):
    records = json.loads((root / f"words_{i}.json").read_text())
    spans = json.loads((root / f"cursor_{i}.json").read_text())
    words = records["words"]
    duration = records["duration"]
    frames = math.ceil(duration * 25)
    lines = [
        """[Script Info]
ScriptType: v4.00+
PlayResX: 1600
PlayResY: 900
WrapStyle: 2
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Body,DejaVu Sans,42,&H00FFFFFF,&H00FFFFFF,&H001C1510,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text"""
    ]

    def add(t, u, style, txt):
        lines.append(f"Dialogue: 0,{stamp(t)},{stamp(u)},Body,,0,0,0,,{{{style}}}{txt}")

    add(0, duration, r"\pos(1488,303)\fs26\c&HD1C49C&", f"{i + 1:02}   /   {count:02}")
    add(0, duration, r"\pos(1488,396)\fs24\b1", r"\N".join(textwrap.wrap(chapter, 15)))
    pos = None
    for j, span in enumerate(spans):
        t = span["start"]
        u = spans[j + 1]["start"] if j + 1 < len(spans) else duration
        x, y = [round(v * d / 1000) for v, d in zip(span["xy"], [1376, 768])]
        old = pos or (x, y)
        add(
            t,
            u,
            rf"\an7\move({old[0]},{old[1]},{x},{y},0,180)\p1\bord2\3c&HFFFFFF&\c&H324CEE&",
            "m 0 0 l 10 29 15 18 28 15",
        )
        pos = (x, y)
    start = 0
    for j, w in enumerate(words):
        if j - start >= 7 or w["text"].endswith((".", "!", "?", ",", ";")) or j == len(words) - 1:
            text = " ".join(a["text"] for a in words[start : j + 1])
            text = text.replace("{", "(").replace("}", ")").replace("\\", "")
            add(
                words[start]["start"],
                words[j + 1]["start"] if j + 1 < len(words) else duration,
                r"\pos(800,834)",
                r"\N".join(textwrap.wrap(text, 65)),
            )
            start = j + 1
    folder = root / "render"
    folder.mkdir(exist_ok=True)
    sub = folder / f"{i}.ass"
    sub.write_text("\n".join(lines) + "\n")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-filter_complex_threads",
        "3",
        "-loop",
        "1",
        "-framerate",
        "25",
        "-i",
        str(root / "slides" / f"final_{i}.png"),
        "-i",
        str(root / "heads" / f"{i}.mp4"),
        "-filter_complex",
        f"[0:v]scale=1376:768,pad=1600:900:0:0:color=0x101B2B[bg];[1:v]scale=208:208[face];[bg][face]overlay=1384:22,drawbox=0:768:{round((i + 1) * 1600 / count)}:4:color=0x58CFBA:t=fill,ass={i}.ass[out]",
        "-map",
        "[out]",
        "-threads",
        "5",
        "-frames:v",
        str(frames),
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        f"{i}.tmp.mp4",
    ]
    subprocess.run(cmd, cwd=folder, check=True)
    (folder / f"{i}.tmp.mp4").replace(folder / f"{i}.mp4")
    return frames


def merge(root, wait=False, changed=None):
    root = Path(root).resolve()
    sections = json.loads((root / "script.json").read_text())["sections"]
    folder = root / "render"
    waves = []
    timeline = []
    total = 0
    for i, s in enumerate(sections):
        for file in [
            root / "heads" / f"{i}.mp4",
            root / f"cursor_{i}.json",
            root / f"words_{i}.json",
        ]:
            if wait:
                for _ in range(900):
                    if file.is_file():
                        break
                    time.sleep(2)
            if not file.is_file():
                raise FileNotFoundError(file)
        wav, sr = sf.read(root / "speech" / f"{i}.wav")
        assert sr == 24000 and wav.ndim == 1
        if changed is None or i in changed:
            frames = encode(root, i, len(sections), s["chapter"])
        else:
            if not (folder / f"{i}.mp4").is_file() or not (folder / f"{i}.ass").is_file():
                raise FileNotFoundError(f"Missing reused render on page {i + 1}")
            frames = math.ceil(json.loads((root / f"words_{i}.json").read_text())["duration"] * 25)
        gap = frames * 960 - len(wav)
        assert abs(gap) < 961
        waves.append(np.pad(wav, (0, max(0, gap)))[: frames * 960])
        timeline.append(dict(index=i, title=s["chapter"], start=total / 25, frames=frames))
        total += frames
        print(i, frames, "frames", flush=True)
    sf.write(folder / "all.wav", np.concatenate(waves), 24000)
    (folder / "concat.txt").write_text("".join(f"file '{i}.mp4'\n" for i in range(len(sections))))
    (root / "timeline.json").write_text(json.dumps(timeline, indent=2))
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-i",
            "concat.txt",
            "-i",
            "all.wav",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "../final.mp4",
        ],
        cwd=folder,
        check=True,
    )


if __name__ == "__main__":
    from src.page_selection import selected_pages

    count = len(json.loads((Path(sys.argv[1]) / "script.json").read_text())["sections"])
    merge(sys.argv[1], "--wait" in sys.argv, set(selected_pages(count)))
