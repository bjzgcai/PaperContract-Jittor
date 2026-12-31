def pdf_to_markdown(pdf_path, out_dir):
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            root / "jittor-python",
            root / "src/models/jt_layout.py",
            Path(pdf_path).resolve(),
            Path(out_dir).resolve(),
        ],
        cwd=root,
        check=True,
    )
    return (Path(out_dir) / "paper.md").read_text()
