#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ "$python_bin" == .venv/bin/python && ! -x "$python_bin" ]]; then
  case "${1:-}" in
    -h|--help|--list) python_bin=python3 ;;
    *) echo 'Run bash scripts/install.sh first or set PYTHON_BIN.' >&2; exit 1 ;;
  esac
fi
exec "$python_bin" scripts/download_models.py "$@"
