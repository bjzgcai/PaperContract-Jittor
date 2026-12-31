#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../ditto-talkinghead"
export JITTOR_DEVICE="${JITTOR_DEVICE:-cuda}"
../jittor-python check_runtime.py
../jittor-python compare.py check warp
