"""No services or GPUs needed for these entry-point checks."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.script_gen_wjq import script_gen

ROOT = Path(__file__).resolve().parents[1]


class EntryPointTests(unittest.TestCase):
    def test_shell_help(self):
        for name in [
            "run.sh",
            "scripts/install.sh",
            "scripts/verify_pipeline.sh",
            "download_models.sh",
            "t3_revise.sh",
        ]:
            with self.subTest(name=name):
                subprocess.run(["bash", "-n", name], check=True, cwd=ROOT)
                subprocess.run(
                    ["bash", name, "--help"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL
                )

    def test_provider_script(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "paper.md").write_text("Test content")
            script = root / "script.json"
            expected = {
                "title": "Demo",
                "sections": [{"chapter": "Intro", "narration": "Example."}],
            }

            def run():
                with redirect_stdout(StringIO()):
                    script_gen(
                        None,
                        "test",
                        ROOT / "src/prompts/script_new2.txt",
                        root,
                        script,
                        MAX_RETRY=1,
                        paper_type="pdf",
                    )

            with patch("src.script_gen_wjq.client_generation", return_value="Bad format"):
                with self.assertRaises(ValueError):
                    run()
            self.assertFalse(script.exists())
            with patch("src.script_gen_wjq.client_generation", return_value=json.dumps(expected)):
                run()
            self.assertEqual(json.loads(script.read_text()), expected)
