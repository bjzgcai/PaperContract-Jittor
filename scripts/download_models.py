"""Fetch and verify the original model files in models.lock.json."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def verify(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Size mismatch for {path}")
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            sha.update(buf)
    if sha.hexdigest() != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(item, path, source, offline):
    repo, remote = item["repo"], item["remote"]
    if repo == "local":
        shutil.copyfile(ROOT / remote, path)
    elif source:
        shutil.copyfile(source / item["path"], path)
    elif repo.startswith("https://"):
        if offline:
            raise FileNotFoundError(
                "Direct download disabled. Supply --source or preinstall " + item["path"]
            )
        with urlopen(repo + remote, timeout=120) as response, path.open("wb") as target:
            shutil.copyfileobj(response, target, 8 << 20)
    else:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=repo, filename=remote, revision=item["revision"], local_files_only=offline
        )
        shutil.copyfile(cached, path)


def install(item, check=False, source=None, offline=False):
    name = Path(item["path"])
    if (
        name.is_absolute()
        or ".." in name.parts
        or name.parts[0] not in {"weights", "ditto-talkinghead"}
    ):
        raise ValueError(f"Invalid destination {name}")
    dest = ROOT / name
    if dest.is_file():
        verify(dest, item)
        return
    if check or dest.is_symlink():
        raise FileNotFoundError(dest)
    if not dest.parent.resolve().is_relative_to(ROOT):
        raise ValueError(f"Refusing to write outside project: {dest.parent}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish atomically without overwriting a concurrent install.
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        path = Path(temp) / dest.name
        fetch(item, path, source, offline)
        verify(path, item)
        try:
            os.link(path, dest)
        except FileExistsError:
            verify(dest, item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include optional Qwen and ECAPA")
    parser.add_argument("--source", type=Path, help="Offline mirror with project-relative paths")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Check installed files without network access"
    )
    mode.add_argument(
        "--list", action="store_true", help="Print paths, byte sizes and sources only"
    )
    mode.add_argument(
        "--offline", action="store_true", help="Use local files and Hugging Face cache only"
    )
    args = parser.parse_args()
    if args.source and not args.source.is_dir():
        parser.error("--source must be an existing mirror directory")
    items = [
        i
        for i in json.loads((ROOT / "models.lock.json").read_text())
        if args.all or not i["optional"]
    ]
    print(
        f"{len(items)} files, {sum(i['size'] for i in items) / 2**30:.2f} GiB installed", flush=True
    )
    errors = []
    for item in items:
        if args.list:
            print(item["path"], item["size"], item["repo"], item["remote"])
            continue
        try:
            install(item, args.check, args.source, args.offline)
        except Exception as exc:
            errors.append(item["path"])
            print(f"FAILED {item['path']}: {exc}", file=sys.stderr, flush=True)
            if not args.check:
                break
        else:
            print("OK", item["path"], flush=True)
    if errors:
        raise SystemExit(
            f"{len(errors)} failure(s). Existing files preserved. Check disk space, source and access, then rerun."
        )
    if not args.list:
        print("Verified", len(items), "original files")


if __name__ == "__main__":
    main()
