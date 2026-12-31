"""The checkpoint reader has a single required source."""
import inspect
import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.models.checkpoint_io import load_weights


class OriginalWeightsTest(unittest.TestCase):
    def test_missing_checkpoint_is_fatal_even_with_an_adjacent_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.pth"
            np.savez(str(path) + ".npz", tensor=np.ones(1))
            with self.assertRaises(FileNotFoundError):
                load_weights(path)

    def test_no_alternate_source_parameter(self):
        self.assertEqual(list(inspect.signature(load_weights).parameters), ["path"])
