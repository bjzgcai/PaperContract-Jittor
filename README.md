# PaperContract-Jittor

### (AAAI27) PaperContract: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State

**[Jingqi Wu](https://github.com/BeJane)**, [Zheng Li](https://zhengli97.github.io/), [Xiang Li](https://scholar.google.com/citations?user=oamjJdYAAAAJ), [Ming-Ming Cheng](https://mmcheng.net/), [Shikun Feng](https://fengshikun.github.io/), [Shiqi Yu](https://faculty.sustech.edu.cn/?tagid=yusq&iscss=1&snapid=1&orderby=date&go=2&lang=en), Qinghe Huang

**Repository created by Jingqi Wu**

Turn a research paper, a reference voice, and a portrait into a narrated presentation video. The pipeline combines slide images, synchronized subtitles, a moving pointer, and a talking head in one MP4.

This is an independent **Jittor inference port** of [PaperContract](https://github.com/bjzgcai/PaperContract). It runs local models on NVIDIA GPUs and reads the original published weights without installing PyTorch. You can bring an existing narration script and slides, or generate them with a compatible provider.

[Quick start](#quick-start) · [Repository layout](#repository-layout) · [Weights](#model-files) · [Generation](#generate-a-video) · [Verification](#verify-a-run) · [Paper](assets/PaperContract.pdf) · [Citation](#citation)

![PaperContract architecture from the accompanying paper](assets/overview.png)

## Quick start

### 1. Install the environment

Run commands from the repository root. The tested platform is Linux x86-64 with CPython 3.10, GCC 11, CUDA Toolkit 12.8, Jittor 1.3.10.0, and an NVIDIA A100. Install a compatible NVIDIA driver and a CUDA 12.x toolkit with `nvcc` on your PATH. A driver alone cannot compile Jittor operators.

On Ubuntu 22.04, install the system dependencies with:

```bash
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-dev python3.10-venv build-essential \
  ffmpeg libsndfile1 libcairo2 poppler-utils fonts-dejavu-core
nvidia-smi
nvcc --version
bash scripts/install.sh
```

The installer creates `.venv/`, installs [the Python requirements](requirements.txt), configures Jittor to use cuDNN 8 from that environment, runs `pip check`, and tests a CUDA convolution. It changes the Jittor installation inside the project environment only. To choose an interpreter, set `PYTHON_BIN=/path/to/python3.10` for the install command only. Use `./jittor-python` for project Python commands.

First use compiles native code and may fetch Jittor dependencies. Allow space in the project and the Jittor cache. A separate environment or a new source path can trigger another compilation.

### 2. Download the weights

```bash
bash download_models.sh --list
bash download_models.sh
bash download_models.sh --check
```

The default set contains 33 files and takes approximately **40.6 GiB**. The Hugging Face cache, environment, temporary files, and generated outputs need additional space. See [model files](#model-files) for optional and offline installation.

### 3. Generate a video

The fastest way to reproduce an existing presentation is to provide the script and slide images. Prepare these files locally. The repository excludes personal reference media and generated slides.

```text
inputs/
├── paper.pdf
├── portrait.png
├── reference.wav
└── generated/
    ├── script.json
    └── slides/
        ├── final_0.png
        ├── final_1.png
        └── ...
```

Use a clear, single-speaker English recording and a front-facing portrait you have permission to use. The cached script must match the paper. Each section needs a chapter title and narration. Supply one PNG per section, numbered from zero.

```json
{
  "title": "A short presentation",
  "sections": [
    {"chapter": "Motivation", "narration": "We study how a protein changes shape."},
    {"chapter": "Results", "narration": "The experiment compares two methods."}
  ]
}
```

```bash
PAPER_PDF=inputs/paper.pdf REF_IMG=inputs/portrait.png REF_AUDIO=inputs/reference.wav \
REUSE_API=inputs/generated RESULT_DIR=results/demo GPU_LIST=0 bash run.sh
```

Open **`results/demo/final.mp4`**. The output directory also contains `verification.json`, `timeline.json`, the generated speech, alignments, cursor coordinates, and portrait clips. Each new paper or configuration needs a fresh result directory. To reuse the same environment settings, edit a local copy of [.env.example](.env.example) and explicitly source it with `set -a; source .env; set +a`.

## Repository layout

Run the commands below from the repository root. The shell launchers set up the Python import path for the project.

| Task | Command |
| --- | --- |
| Install or check the environment | `bash scripts/install.sh` or `bash scripts/install.sh --check` |
| Download model files | `bash download_models.sh` |
| Generate a video | `bash run.sh` |
| Revise selected pages | `bash t3_revise.sh --help` |
| Verify a complete run | `bash scripts/verify_pipeline.sh` |
| Check Ditto on the GPU | `bash scripts/verify-jittor.sh` |

- [scripts/](scripts/) contains CLI entry points, installation and verification commands.
- [src/](src/) coordinates paper parsing, narration, rendering and revision.
- [src/models/](src/models/) contains Jittor models and original checkpoint readers.
- [src/slides/](src/slides/) contains slide generators and their prompts.
- [src/verification/](src/verification/) checks runtime records, model files and video outputs.
- [ditto-talkinghead/](ditto-talkinghead/) animates the portrait.
- [docs/](docs/), [examples/](examples/) and [tests/](tests/) contain guides, sample edits and regression tests.

For Python entry points, use `./jittor-python scripts/video_gen.py --help` or `./jittor-python scripts/revise_script_and_regen.py --help`. Existing result directories keep the same layout.

## Generate a video

### Create a new script and slides

Omit `REUSE_API` and configure a provider before running. This mode sends paper content and prompts to external services and can incur charges. Keep credentials in environment variables outside Git.

```bash
unset REUSE_API
# Set OPENAI_BASE_URL and OPENAI_API_KEY in your shell or secret manager.
PAPER_PDF=inputs/paper.pdf REF_IMG=inputs/portrait.png REF_AUDIO=inputs/reference.wav \
RESULT_DIR=results/new-paper GPU_LIST=0 bash run.sh \
  --script_model "$TEXT_MODEL" --judge_model "$TEXT_MODEL" \
  --style_model "$TEXT_MODEL" --image_generate_model "$IMAGE_MODEL"
```

Set `TEXT_MODEL` and `IMAGE_MODEL` to model IDs supported by your provider. Text calls use chat completions. The default slide backend expects an asynchronous image API that returns `data[0].task_id` from `images/generations` and exposes `tasks/{id}` for polling. Check the adapter in [src/banana_util.py](src/banana_util.py) before using a new provider. A chat-only endpoint cannot supply the slide images. The optional PPT backend also needs LibreOffice.

### Stages and resource settings

| Stage | Operation | Main output |
| --- | --- | --- |
| 0 | Parse the PDF with PyMuPDF and Heron, then create or load narration | `pdf_content/`, `script.json` |
| 1 | Generate slides or import the matching PNGs | `slides/final_N.png` |
| 2 | Transcribe the reference and synthesize narration with F5-TTS and Vocos | `speech/N.wav` |
| 3 | Align words with Wav2Vec2 and transcribe the generated audio with Whisper | `words_N.json`, `speech_verify.json` |
| 4 | Run the UI-TARS visual encoder and language decoder | `vision_N.npy`, `cursor_N.json` |
| 5 | Animate the portrait with Ditto, render and check the MP4 | `heads/`, `final.mp4` |

`REUSE_API` imports only the contract and slide images. The wrapper still parses the PDF and computes the local outputs. Stage 1 is removed from the generation list after the cached slides are copied.

- `STAGES="0 1"` runs just the first two stages. Later stages need their input artifacts in the same result directory.
- `GPU_LIST=0,1` uses the first GPU for the early stages and assigns portrait clips across both devices.
- Only original model files are supported. Missing checkpoints stop the run. UI-TARS uses FP32. Whisper reads the Systran FP16 release and computes in FP32.
- `JT_STREAM_WEIGHTS=1` stages language weights from host RAM one layer at a time. Allow enough host RAM for the full model. Set it to `0` only when the GPU can hold the language layers and intermediate tensors.
- Add `--resume` only for interrupted runs with identical inputs, model files, and settings. Existing outputs can otherwise be stale.
- See [Localized revision](docs/revision.md) to edit selected pages of an existing Jittor result. Use `bash t3_revise.sh --help` or `./jittor-python scripts/video_gen.py --help` for command options.

## Model files

[models.lock.json](models.lock.json) lists each source, revision, destination, byte size, and SHA-256. The downloader checks files before publishing them and preserves existing files on a mismatch. If a file is corrupt, move it aside after verifying its path and rerun the command. Only use trusted model files and Ditto configurations.

| Components | Source and format |
| --- | --- |
| PDF layout | [Docling Heron](https://huggingface.co/docling-project/docling-layout-heron) · Safetensors |
| Reference and output transcription | [Systran large-v2](https://huggingface.co/Systran/faster-whisper-large-v2) and [large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) · CTranslate2 data read by [ct.py](src/models/ct.py) |
| Voice synthesis | [F5-TTS v1 Base](https://huggingface.co/SWivid/F5-TTS) and [Vocos](https://huggingface.co/charactr/vocos-mel-24khz) |
| Word alignment | Wav2Vec2 ASR, English LS-960 · original TorchAudio checkpoint |
| Pointer prediction | [UI-TARS 1.5 7B](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B) · Safetensors |
| Portrait animation | [Ditto](https://huggingface.co/digital-avatar/ditto-talkinghead) · six main networks and six auxiliary graphs |
| Optional local script and speaker models | [Qwen2.5 7B Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and [ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) |

```bash
bash download_models.sh --all                   # 39 files, about 54.9 GiB
bash download_models.sh --all --check           # local integrity check
bash download_models.sh --source /path/to/mirror
bash download_models.sh --offline               # reuse local files and the HF cache
```

An offline mirror follows the project-relative `path` entries in the manifest. The direct Wav2Vec2 download must already be present for `--offline`. Use `HF_HOME` to select a cache, `HF_ENDPOINT` for a trusted compatible endpoint and `HF_TOKEN` if authentication is required. Git contains the F5 vocabulary and synthetic numerical test fixtures. Large model checkpoints stay outside version control.

The checkpoint reader supports the specified tensor layouts. The ONNX parser uses Jittor operators for the bundled graph architectures. Neither PyTorch nor ONNX Runtime is required for inference. FFmpeg, text extraction, and media preprocessing include CPU work.

## Verify a run

```bash
bash scripts/install.sh --check
.venv/bin/python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 bash scripts/verify-jittor.sh
./jittor-python src/verification/audit_video.py results/demo
```

[Verification notes](docs/verification.md) include the strict runtime audit and the measured 15-slide regression. The optional [Ditto comparison](ditto-talkinghead/README.md) has separate reference dependencies.

## Citation

This port is based on [PaperContract](https://github.com/bjzgcai/PaperContract). Please cite the original paper when using this project for research.

```bibtex
@inproceedings{wu2027papercontract,
  title     = {{PaperContract}: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State},
  author    = {Wu, Jingqi and Li, Zheng and Li, Xiang and Cheng, Ming-Ming and Feng, Shikun and Yu, Shiqi and Huang, Qinghe},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and acknowledgments

See [LICENSE](LICENSE), [NOTICE](NOTICE), and the [Ditto license](ditto-talkinghead/LICENSE). Thanks to the original PaperContract authors, [Paper2Video](https://github.com/showlab/Paper2Video), [Ditto](https://github.com/antgroup/ditto-talkinghead), and the model authors listed above. Review each model's terms before use or redistribution.
