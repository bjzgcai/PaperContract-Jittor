"""Network-free dependency and immutable-reuse checks."""

from copy import deepcopy
from pathlib import Path
import tempfile, unittest
from unittest.mock import patch
from src.revision import ARTIFACTS, apply_patch, plan, prepare, read, write
from src.page_selection import selected_pages


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            "title": "T",
            "sections": [
                {"chapter": f"C{i}", "narration": f"Line {i}.", "visual_text": {"caption": str(i)}}
                for i in range(15)
            ],
        }

    def edit(self, **fields):
        return apply_patch(self.base, {"edits": [dict(page=3, **fields)]})

    def test_narration(self):
        new = self.edit(narration="Updated.")
        _, dirty = plan(self.base, new)
        for name in ARTIFACTS:
            self.assertEqual(dirty[name], [] if name in ("slide", "vision") else [2])
        self.assertEqual(self.base["sections"][2]["narration"], "Line 2.")

    def test_image_only(self):
        for mapping, dirty in (
            plan(self.base, self.base, [1]),
            plan(self.base, apply_patch(self.base, {"edits": [dict(page=2, chapter="New title")]})),
        ):
            self.assertEqual(mapping, list(range(15)))
            for kind in ("speech", "head", "alignment"):
                self.assertFalse(dirty[kind])
            for kind in ("slide", "vision", "cursor", "render"):
                self.assertEqual(dirty[kind], [1])

    def test_unchanged(self):
        self.assertFalse(any(plan(self.base, deepcopy(self.base))[1].values()))

    def test_insertion_and_deletion(self):
        new = deepcopy(self.base)
        new["sections"].insert(3, dict(chapter="Added", narration="New."))
        mapping, dirty = plan(self.base, new)
        self.assertEqual(mapping[3:6], [None, 3, 4])
        self.assertEqual(dirty["speech"], [3])
        self.assertEqual(dirty["render"], list(range(16)))
        mapping, dirty = plan(new, self.base)
        self.assertEqual(mapping[3], 4)
        self.assertFalse(dirty["head"])

    def test_range(self):
        for page in (0, 16, True):
            with self.assertRaises(ValueError):
                apply_patch(self.base, {"edits": [dict(page=page, chapter="x")]})
        with patch.dict("os.environ", JT_REVISION_PAGES="[2]"):
            self.assertEqual(selected_pages(15), [2])
            with self.assertRaises(ValueError):
                selected_pages(2)

    def test_prepare_has_no_stale_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src"
            dst = Path(d) / "dst"
            (src / "pdf_content").mkdir(parents=True)
            (src / "reference.txt").write_text("Test")
            write(
                src / "speech_verify.json",
                [
                    dict(slide=i, narration=s["narration"])
                    for i, s in enumerate(self.base["sections"])
                ],
            )
            for pattern in ARTIFACTS.values():
                for i in range(15):
                    p = src / pattern.format(i)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(f"fixture {i}")
            new = self.edit(narration="Updated.")
            mapping, dirty = plan(self.base, new)
            reused = prepare(src, dst, self.base, new, mapping, dirty)
            self.assertEqual(len(reused), 114)
            self.assertFalse((dst / "render/2.mp4").exists())
            self.assertTrue((dst / "render/12.mp4").exists())
            self.assertTrue((dst / "vision_2.npy").exists())
            self.assertIsNone(read(dst / "speech_verify.json")[2])
            (dst / "heads/12.mp4").write_text("change")
            self.assertEqual((src / "heads/12.mp4").read_text(), "fixture 12")
