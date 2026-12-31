#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help ]]; then
  echo 'Set PAPER_PDF, REF_IMG, REF_AUDIO and REUSE_API. Use a new RESULT_DIR.'
  exit 0
fi
: "${PAPER_PDF:?Set PAPER_PDF}" "${REF_IMG:?Set REF_IMG}" "${REF_AUDIO:?Set REF_AUDIO}" "${REUSE_API:?Set REUSE_API}"
for file in "$PAPER_PDF" "$REF_IMG" "$REF_AUDIO" "$REUSE_API/script.json"; do
  [[ -s "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
export RESULT_DIR="${RESULT_DIR:-results/verified-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$(dirname "$RESULT_DIR")"
mkdir "$RESULT_DIR"
export JT_AUDIT="$RESULT_DIR/runtime.jsonl" JT_STRICT_ORIGINAL=1 JT_REQUIRE_ORIGINAL=1
export JT_LM_PRECISION=original JT_STREAM_WEIGHTS=1 NVIDIA_TF32_OVERRIDE=0
export JITTOR_DEVICE=cuda STAGES='0 1 2 3 4 5' OPENBLAS_NUM_THREADS=1
export PYTHON_BIN="$PWD/jittor-python" DITTO_PYTHON="$PWD/jittor-python"
unset DITTO_ROOT DITTO_SCRIPT DITTO_DATA_ROOT DITTO_CFG_PKL
bash download_models.sh --check | tee "$RESULT_DIR/preflight.log"
bash run.sh 2>&1 | tee "$RESULT_DIR/run.log"
.venv/bin/python verify_original_run.py "$RESULT_DIR" "$REUSE_API" "$RESULT_DIR/run.log" "$RESULT_DIR/preflight.log"
