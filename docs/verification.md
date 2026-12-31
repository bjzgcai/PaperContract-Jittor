# Reproduce the original-weight check

Use the [installation and cached-input instructions](../README.md#quick-start) first. Run from the repository root. The wrapper creates a new result directory and stops if it already exists.

```bash
PAPER_PDF=inputs/paper.pdf REF_IMG=inputs/portrait.png REF_AUDIO=inputs/reference.wav \
REUSE_API=inputs/generated GPU_LIST=0 RESULT_DIR=results/verified \
bash scripts/verify_pipeline.sh
```

This invokes `run.sh` for all six stages with the default F5 and Ditto configuration. It requires original weights, disables the legacy NPZ fallback and TF32, and streams the language layers. It rejects cross-run result reads and unexpected files in the supplied API cache through Python audit hooks. The hooks check participating Python processes, not arbitrary native code.

| Record | What to check |
| --- | --- |
| `preflight.log` | SHA-256 checks for the default model manifest |
| `runtime.jsonl` | Process IDs, Jittor version, CUDA state, checkpoint paths and blocked backend checks |
| `run.log` | Stage progress and errors |
| `verification.json` | Decoding, timestamps, durations and per-slide transcript similarity |
| `original_run.json` | Consolidated verification report, including input and output digests |

The audio score compares token sequences using Python's SequenceMatcher. It does not measure word accuracy or judge pronunciation, lip sync, or pointer placement. Inspect these before sharing a video. Logs and input metadata can contain personal details. Keep results private unless reviewed.

## Reference run

Before packaging, a 29-page BridgeDock paper was processed with a cached script and 15 cached slide images. All other media and model outputs were generated locally. The script and personal reference inputs are excluded from the distribution.

| Measurement | Observed |
| --- | --- |
| Device and framework | One A100, Jittor 1.3.10.0 |
| Model processes | 22 with CUDA enabled |
| Original weight and support files | 33 verified |
| Elapsed time | 62 min 59 s |
| Video | 1600 × 900, 25 fps, 6,315 frames |
| Video and audio duration | 252.60 s each |
| Pointer positions | 56 |
| Mean transcript similarity | 94.06% |

Runtime depends on the paper, available memory, kernel cache, host-to-device bandwidth and hardware. Generated results can vary across runs.
