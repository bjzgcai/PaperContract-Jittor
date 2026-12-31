# Localized revision

Start with a complete, verified Jittor F5/Ditto result directory. Keep the original reference image and audio accessible at the paths in `video_gen.py/args.json`. The MP4 alone lacks the script, PDF content, reference transcript, verification records and per-page assets required for reuse.

Run from the project root with the installed environment and official weights. Choose a new directory outside the source for every revision.

```bash
GPU_LIST=0 bash t3_revise.sh --source results/original15 \
  --target results/revision_page3 --patch examples/revise_page3.json
```

The example replaces only the narration of page 3 in the BridgeDock presentation. It needs no API key. Patch page numbers start at **1**. Each page may appear once. Supported fields are `narration`, `chapter`, `visual_text` and `visual_elements`. Supply the full replacement value for each edited field.

## Other edits

- Use `--script revised.json` in place of `--patch` for a complete edited script, including insertions, deletions or moves.
- For a visual change, pass `--slides DIR` with replacement images named by **zero-based target index**. For page 3 use `final_2.png`. For an image-only revision pass the original script with `--script`. Missing changed slides require the configured GenAI image service and credentials.
- Use `--revision_prompt "Shorten the narration on page 3."` with `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL` for a text model request. This sends the prompt, paper text and script to the configured service. The local planner compares actual sections before launching any workers. For batch processing use `bash t3_revise.sh instructions.txt` and see `bash t3_revise.sh --help`.
- An identical script with no replacement images produces no new video.

| Edit | Recomputed work |
| --- | --- |
| Narration | Voice, alignment, speech check, cursor, presenter, subtitles and page video |
| Slide image or chapter | Slide, vision features, cursor, subtitles and page video |
| Page move or count change | Page videos with changed numbering or total count. Crossing the title-page boundary also invalidates the slide. |

Unchanged assets are copied into the destination. The final mux copies video streams and encodes the combined AAC track. A duration change shifts later timestamps. Compare the lossless PCM for each page before AAC encoding.

## Verification

The launcher checks the model manifest and forces original precision with quantization and legacy fallback disabled. Review `revision_plan.json` for the page mapping and `revision_report.json` for file digests, preserved video packets and PCM, transcripts, model files and GPU runtime records. To repeat the audit after generation run

```bash
.venv/bin/python -m src.revision_audit results/original15 results/revision_page3
```

The GPU integration test covers a local narration edit on a 15-page presentation. The API paths require separate credentials and were not exercised by that test.
