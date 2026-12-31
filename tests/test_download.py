"""Network-free tests for the installation and integrity rules."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from scripts import download_models as models


class DownloadTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.mirror = self.root / "mirror"
        self.name = "weights/test/data.bin"
        self.source = self.mirror / self.name
        self.dest = self.root / self.name
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"test")
        self.item = dict(
            path=self.name,
            repo="example/model",
            remote="data.bin",
            size=4,
            sha256=hashlib.sha256(b"test").hexdigest(),
        )
        project = patch.object(models, "ROOT", self.root)
        project.start()
        self.addCleanup(project.stop)

    def test_mirror_and_check(self):
        models.install(self.item, source=self.mirror)
        self.assertEqual(self.dest.read_bytes(), b"test")
        with patch.object(
            models, "fetch", side_effect=AssertionError("Unexpected network")
        ):
            models.install(self.item, check=True)
            models.install(self.item)
            with self.assertRaises(FileNotFoundError):
                models.install(dict(self.item, path="weights/missing"), check=True)

    def test_corrupt_download_is_never_published(self):
        self.source.write_bytes(b"bad!")
        with self.assertRaises(ValueError):
            models.install(self.item, source=self.mirror)
        self.assertFalse(self.dest.exists())

    def test_preserves_existing_files(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(b"user")
        with self.assertRaises(ValueError):
            models.install(self.item, source=self.mirror)
        self.assertEqual(self.dest.read_bytes(), b"user")

    def test_rejects_parent_traversal(self):
        with self.assertRaises(ValueError):
            models.install(dict(self.item, path="weights/../outside"))

    def test_remote_fetch_uses_revision(self):
        import huggingface_hub

        with patch.object(
            huggingface_hub, "hf_hub_download", return_value=str(self.source)
        ) as fetch:
            models.install(dict(self.item, revision="pinned"), offline=True)
            fetch.assert_called_once_with(
                repo_id="example/model",
                filename="data.bin",
                revision="pinned",
                local_files_only=True,
            )


class ManifestTests(unittest.TestCase):
    def test_lock(self):
        items = json.loads((models.ROOT / "models.lock.json").read_text())
        self.assertEqual(len(items), len({i["path"] for i in items}))
        self.assertEqual(sum(not i["optional"] for i in items), 33)
        for item in items:
            self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")
            if item["repo"] == "local":
                models.verify(models.ROOT / item["remote"], item)
