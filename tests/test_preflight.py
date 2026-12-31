import unittest

from src.verification.verify_clean_run import check_preflight


class PreflightTest(unittest.TestCase):
    def test_preflight_is_separate_from_model_workers(self):
        row = dict(script="download_models.py", strict=True, files=["model"], end=2)
        run = dict(script="video_gen.py", start=3)
        self.assertEqual(check_preflight([row, run], {"model"}), 1)
        self.assertEqual(check_preflight([run], {"model"}), 0)
        for records in ([row, row, run], [run, row], [dict(row, end=4), run],
                        [dict(row, files=[]), run], [dict(row, strict=False), run]):
            with self.assertRaises(RuntimeError):
                check_preflight(records, {"model"})
