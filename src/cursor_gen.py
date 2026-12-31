"""Run the two UI-TARS components in isolated Jittor processes."""

import subprocess, os
from pathlib import Path


def generate(result_dir):
    root = Path(__file__).resolve().parents[1]
    for script in ("jt_vision.py", "jt_cursor.py"):
        subprocess.run(
            [root / "jittor-python", root / "src/models" / script],
            cwd=root,
            env=dict(os.environ, JT_RESULT=str(Path(result_dir).resolve())),
            check=True,
        )
