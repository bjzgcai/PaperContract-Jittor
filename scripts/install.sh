#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-python3.10}"
export TMPDIR="$PWD/.tmp"
mkdir -p "$TMPDIR"
export PIP_NO_CACHE_DIR=1
if [[ ${1:-} == --help ]]; then
  echo 'Usage: [PYTHON_BIN=python3.10] bash scripts/install.sh [--check]'
  exit 0
fi
[[ $# == 0 || ($# == 1 && $1 == --check) ]] || { echo 'Unknown arguments' >&2; exit 2; }
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Requires Linux x86_64' >&2; exit 1; }
for tool in gcc g++ make nvcc ffmpeg ffprobe; do
  command -v "$tool" >/dev/null || { echo "Missing $tool on PATH" >&2; exit 1; }
done
nvcc --version | grep -q 'release 12\.' || { echo 'CUDA toolkit 12.x required' >&2; exit 1; }
filters=$(ffmpeg -hide_banner -filters 2>&1)
grep -q ' ass ' <<< "$filters" || { echo 'FFmpeg needs libass' >&2; exit 1; }
if [[ ${1:-} != --check ]]; then
  if [[ ! -x .venv/bin/python ]]; then
    "$python_bin" -c 'import sys; assert sys.version_info[:2] == (3,10), "Requires CPython 3.10"'
    "$python_bin" -m venv .venv
  fi
  .venv/bin/python -c 'import sys; assert sys.version_info[:2]==(3,10) and sys.prefix!=sys.base_prefix'
  .venv/bin/python -m pip install 'setuptools==79.0.1' 'wheel==0.45.1' 'numpy==1.26.4'
  .venv/bin/python -m pip install --no-build-isolation -r requirements.txt
  .venv/bin/python scripts/setup_jittor.py
fi
.venv/bin/python -m pip check
./jittor-python scripts/video_gen.py --help >/dev/null
JITTOR_DEVICE=cuda ./jittor-python scripts/check_env.py
