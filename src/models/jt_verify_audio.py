"""Transcribe new audio only, preserving verified records for unchanged pages."""

from src.models.jt_asr import Whisper
from pathlib import Path
from src.page_selection import selected_pages
import json, re, difflib, sys

root = Path(sys.argv[1])
sections = json.loads((root / "script.json").read_text())["sections"]
indices = selected_pages(len(sections))
path = root / "speech_verify.json"
slides = [None] * len(sections) if len(indices) == len(sections) else json.loads(path.read_text())
model = Whisper("weights/asr3")


def tokens(text):
    return re.findall("[a-z0-9]+", text.lower())


for i in indices:
    s = sections[i]
    actual = model.transcribe(str(root / "speech" / f"{i}.wav"))
    score = difflib.SequenceMatcher(None, tokens(s["narration"]), tokens(actual)).ratio()
    slides[i] = dict(slide=i, narration=s["narration"], transcript=actual, token_similarity=score)
    print(f"Slide {i + 1} transcript similarity {score:.3f}", flush=True)
if len(slides) != len(sections) or any(
    not r or r["narration"] != sections[i]["narration"] for i, r in enumerate(slides)
):
    raise ValueError("Incomplete or stale speech verification")
path.write_text(json.dumps(slides, indent=2))
