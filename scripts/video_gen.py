# Author: jingqiwu2020@163.com
import json

import subprocess
import sys
import time

import argparse
import os

from pathlib import Path
import shutil

from openai import OpenAI

from src.save_code import save_dependencies_files
from src.script_gen_wjq import script_gen
from src.pdf2md import pdf_to_markdown

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_TTS_LEXICON_PATH = os.path.join(
    PROJECT,
    "assets",
    "tts_pronunciation_lexicon.json",
)
DEFAULT_LOCAL_QWEN_BASE_URL = None
_F5_TTS_MODEL = None
_F5_TTS_VOCODER_DIR = None


def _timing_path(result_dir):
    return os.path.join(result_dir, "sat.json")


def _slide_backend_suffix(slide_backend):
    return "" if slide_backend == "genai" else f"_{slide_backend}"


def _slide_dir(result_dir, slide_backend):
    return os.path.join(result_dir, f"slides{_slide_backend_suffix(slide_backend)}")


def _slide_script_path(result_dir, slide_backend):
    return os.path.join(
        result_dir,
        _suffix_filename("slide_script.json", _slide_backend_suffix(slide_backend)),
    )


def _ppt_path(result_dir, slide_backend):
    return os.path.join(
        result_dir,
        _suffix_filename("slides.pptx", _slide_backend_suffix(slide_backend)),
    )


def _load_stage_timings(result_dir):
    timing_path = _timing_path(result_dir)
    if os.path.exists(timing_path):
        with open(timing_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    return {}


def _save_stage_timings(result_dir, timings):
    os.makedirs(result_dir, exist_ok=True)
    with open(_timing_path(result_dir), "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=4, ensure_ascii=False)


def _record_stage_timing(result_dir, timings, key, seconds):
    timings[key] = round(float(seconds), 4)
    _save_stage_timings(result_dir, timings)


def _tts_artifact_suffix(model_type):
    return "" if model_type == "f5" else f"_{model_type}"


def _pipeline_artifact_suffix(model_type, slide_backend):
    return f"{_tts_artifact_suffix(model_type)}{_slide_backend_suffix(slide_backend)}"


def _suffix_filename(filename, suffix):
    if not suffix:
        return filename
    stem, ext = os.path.splitext(filename)
    return f"{stem}{suffix}{ext}"


def _stage_key(base_key, model_type, slide_backend="genai"):
    suffix = _pipeline_artifact_suffix(model_type, slide_backend)
    return base_key if not suffix else f"{base_key}{suffix}"


def _is_local_qwen_script_model(model_name):
    normalized = (model_name or "").strip().lower()
    return normalized in {"qwen", "qwen2.5", "qwen2_5", "local_qwen", "local_qwen2.5"}


def _resolve_script_model(model_name, local_qwen_model=None):
    normalized = (model_name or "").strip()
    if _is_local_qwen_script_model(normalized):
        return (
            (
                local_qwen_model
                or os.environ.get("LOCAL_QWEN_MODEL_NAME")
                or os.environ.get("QWEN_MODEL_NAME")
            )
            or "Qwen/Qwen2.5-7B-Instruct"
        ).strip()
    return normalized


def _build_script_client(args):
    base_url = args.script_openai_base_url or args.openai_base_url
    api_key = (
        args.script_openai_api_key
        if args.script_openai_api_key is not None
        else args.openai_api_key
    )
    return OpenAI(base_url=base_url, api_key=api_key or "EMPTY")


def resolve_f5_ref_text(ref_audio, ref_text, **kwargs):
    if ref_text:
        return ref_text, 0.0
    from src.models.jt_asr import Whisper

    start = time.time()
    return Whisper().transcribe(ref_audio), time.time() - start


def _get_f5_tts_model():
    from src.models.jt_voice import Voice

    start = time.time()
    return Voice(), time.time() - start


def _seed_for_slide(tts_seed, slide_idx, attempt=0):
    if tts_seed is None:
        return None
    return int(tts_seed) + slide_idx * 997 + attempt


def inference_f5(text_prompt, save_path, ref_audio, ref_text, seed=None, speed=None, f5tts=None):
    if f5tts is None:
        f5tts, model_load_time = _get_f5_tts_model()
    else:
        model_load_time = 0.0
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # 2. 强制生成空文件（如果不存在则创建，存在则清空）
    with open(save_path, "wb") as f:
        pass  # 仅创建/清空文件
    infer_kwargs = dict(
        ref_file=ref_audio,
        ref_text=ref_text,
        gen_text=text_prompt,
        file_wave=save_path,
        seed=seed,
    )
    if speed is not None:
        infer_kwargs["speed"] = speed
    wav, sr, spec = f5tts.infer(**infer_kwargs)
    return model_load_time


def parse_args():
    parser = argparse.ArgumentParser(description="Paper2Video Pipeline")

    parser.add_argument(
        "--image_generate_model",
        type=str,
        nargs="+",
        default=["gemini-3.1-flash-image-preview-official"],  # "gemini-3-pro-image-preview",
        help="Model(s) used for image generation. If multiple are given, fallback to next on failure.",
    )
    parser.add_argument(
        "--style_model",
        type=str,
        default="gpt-4.1",
        help="Model used for style generation",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4.1",
        help="Model used for judging / evaluation",
    )
    parser.add_argument(
        "--script_model",
        type=str,
        default="gpt-4.1",
        help="Model used for script generation. For local Qwen2.5, pass qwen/qwen2.5 and configure the local endpoint args below.",
    )
    parser.add_argument(
        "--script_openai_base_url",
        type=str,
        default=os.environ.get("SCRIPT_OPENAI_BASE_URL"),
        help="Optional script-generation-only OpenAI-compatible API base URL. Falls back to --openai_base_url.",
    )
    parser.add_argument(
        "--script_openai_api_key",
        type=str,
        default=os.environ.get("SCRIPT_OPENAI_API_KEY"),
        help="Optional script-generation-only OpenAI-compatible API key. Falls back to --openai_api_key.",
    )
    parser.add_argument(
        "--local_qwen_base_url",
        type=str,
        default=os.environ.get("LOCAL_QWEN_BASE_URL"),
        help="Optional local OpenAI-compatible endpoint used when --script_model is qwen/qwen2.5. Set LOCAL_QWEN_BASE_URL when using a local server.",
    )
    parser.add_argument(
        "--local_qwen_api_key",
        type=str,
        default=os.environ.get("LOCAL_QWEN_API_KEY"),
        help="Optional API key for the local Qwen endpoint. Defaults to the script/global OpenAI key, or EMPTY when omitted.",
    )
    parser.add_argument(
        "--local_qwen_model",
        type=str,
        default=os.environ.get(
            "LOCAL_QWEN_MODEL_NAME",
            os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct"),
        ),
        help="Served model name used when --script_model is qwen/qwen2.5.",
    )
    parser.add_argument("--speech_length", type=int, default=1)
    parser.add_argument(
        "--slide_backend",
        type=str,
        default="genai",
        choices=["genai", "ppt"],
        help="Stage-1 slide backend: direct GenAI image generation or python-pptx rendering.",
    )
    parser.add_argument(
        "--slide_action",
        type=str,
        default="auto",
        choices=["auto", "refine", "regenerate"],
        help=(
            "Action used for GenAI slide retries. 'auto' uses the learned decision policy; "
            "the other choices force an ablation action after the seed attempt."
        ),
    )
    parser.add_argument(
        "--ppt_export_dpi",
        type=int,
        default=200,
        help="DPI used when exporting PPT slides to PNG images for downstream video stages.",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="results/papercontract/video",
        help="Base directory for all outputs",
    )
    parser.add_argument("--paper-latex-root", type=str, default=None)
    parser.add_argument(
        "--paper-pdf",
        type=str,
        default=None,
        help="Path to a PDF file. Mutually exclusive with --paper-latex-root.",
    )
    parser.add_argument("--speaker", type=str, default=None)
    parser.add_argument(
        "--ref_img",
        type=str,
        default=None,
        help="Reference image for speaker head generation",
    )
    parser.add_argument(
        "--gpu_list",
        type=lambda s: [int(x) for x in s.split(",")],
        default=[0],
        help="GPU list for talking head generation (e.g. 0,1)",
    )

    parser.add_argument(
        "--model_type",
        type=str,
        default="f5",
        choices=["f5", "innovative", "s2pro"],
        help="TTS model type selector",
    )

    parser.add_argument(
        "--talking_model",
        type=str,
        default="ditto",
        choices=["ditto"],
        help="Talking head model used in stage 5.",
    )

    parser.add_argument(
        "--ditto_root",
        type=str,
        default=os.environ.get("DITTO_ROOT"),
        help="Optional local Ditto repo path. Defaults to ./ditto-talkinghead.",
    )

    parser.add_argument(
        "--ditto_python",
        type=str,
        default=os.environ.get("DITTO_PYTHON")
        or os.path.join(PROJECT, "jittor-python"),
        help="Optional Python executable used to run Ditto. Defaults to the isolated jittor-python launcher.",
    )

    parser.add_argument(
        "--ditto_script",
        type=str,
        default=os.environ.get("DITTO_SCRIPT"),
        help="Optional Ditto inference entry script. Defaults to inference.py under ditto_root.",
    )

    parser.add_argument(
        "--ditto_data_root",
        type=str,
        default=os.environ.get("DITTO_DATA_ROOT"),
        help="Optional Ditto model directory. Defaults to auto-detected checkpoints under ditto_root.",
    )

    parser.add_argument(
        "--ditto_cfg_pkl",
        type=str,
        default=os.environ.get("DITTO_CFG_PKL"),
        help="Optional Ditto config pickle. Defaults to the bundled Ditto model config under ditto_root/checkpoints/ditto_cfg.",
    )

    parser.add_argument(
        "--ref_audio",
        type=str,
        default=None,
        help="Reference audio path",
    )

    parser.add_argument(
        "--ref_text",
        type=str,
        default=None,
        help="Optional reference text",
    )
    parser.add_argument(
        "--tts_ref_lang",
        type=str,
        default="en",
        help="Reference audio language used by TTS transcription/alignment helpers.",
    )
    parser.add_argument(
        "--tts_lexicon_path",
        type=str,
        default=DEFAULT_TTS_LEXICON_PATH,
        help="Pronunciation lexicon JSON used by innovative/S2-Pro TTS.",
    )
    parser.add_argument(
        "--tts_disable_auto_lexicon",
        action="store_true",
        default=False,
        help="Disable automatic technical text normalization in innovative/S2-Pro TTS.",
    )
    parser.add_argument(
        "--fish_api_key",
        type=str,
        default=os.environ.get("FISH_API_KEY"),
        help="Optional Fish Audio API key used when innovative/S2-Pro TTS enables Fish backend.",
    )
    parser.add_argument(
        "--tts_seed",
        type=int,
        default=42,
        help="Fixed RNG seed for F5-TTS in innovative mode to ensure consistent voice across chunks.",
    )
    parser.add_argument(
        "--tts_allow_asr_downloads",
        action="store_true",
        default=False,
        help="Compatibility flag. Jittor Whisper reads local weights only.",
    )
    parser.add_argument("--script_prompt_path", type=str, default="src/prompts/script_new2.txt")
    parser.add_argument(
        "--use_style",
        action="store_true",
        default=True,
        help="Enable style consistency control (default: True). Use --no_style to disable.",
    )
    parser.add_argument(
        "--no_style",
        action="store_true",
        default=False,
        help="Disable style consistency control.",
    )

    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        default=[0],
        help="Pipeline stages to run (e.g., --stages 1 2 3)",
    )

    parser.add_argument(
        "--openai_base_url",
        type=str,
        default=os.environ.get("OPENAI_BASE_URL"),
        help="OpenAI-compatible API base URL",
    )

    parser.add_argument(
        "--openai_api_key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="OpenAI-compatible API key",
    )
    parser.add_argument(
        "--reuse-api",
        type=Path,
        help="Directory with script.json and slides/final_N.png",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue with unchanged inputs in an existing result directory",
    )
    return parser.parse_args()


# ===== main =====
if __name__ == "__main__":
    args = parse_args()
    root = Path(args.result_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.reuse_api and not args.resume and (root / "final.mp4").exists():
        raise FileExistsError("Select a fresh result directory")
    args.result_dir = str(root)
    os.environ.update(
        JT_RESULT=str(root),
        CUDA_VISIBLE_DEVICES=str(args.gpu_list[0]),
        JT_SEED=str(args.tts_seed or 42),
    )
    if args.ref_audio:
        os.environ["JT_REF_AUDIO"] = os.path.abspath(args.ref_audio)
    if args.reuse_api:
        contract = json.loads((args.reuse_api / "script.json").read_text())
        if not isinstance(contract, dict) or not contract.get("sections"):
            raise ValueError("Cached script.json needs a nonempty sections array")
        if args.reuse_api.resolve() == root:
            raise ValueError("Use a separate result directory")
        if 0 in args.stages:
            shutil.copyfile(args.reuse_api / "script.json", root / "script.json")
        if 1 in args.stages:
            (root / "slides").mkdir(exist_ok=True)
            for i in range(len(json.loads((root / "script.json").read_text())["sections"])):
                name = f"final_{i}.png"
                shutil.copyfile(args.reuse_api / "slides" / name, root / "slides" / name)
            args.stages = [i for i in args.stages if i != 1]
    if args.talking_model != "ditto" and 5 in args.stages:
        raise ValueError("Jittor rendering requires Ditto")
    if args.reuse_api and args.slide_backend != "genai":
        raise ValueError("Use --slide_backend genai for cached generated slides")

    print("Running stages", args.stages, "in", root)
    stage_timings = _load_stage_timings(args.result_dir)

    # Validate input source
    if args.paper_pdf is None and args.paper_latex_root is None:
        raise ValueError("Provide --paper-pdf or --paper-latex-root.")

    if args.paper_pdf and args.paper_latex_root:
        print("Error: --paper-pdf and --paper-latex-root are mutually exclusive.")
        sys.exit(1)

    # Determine paper root and type
    if args.paper_pdf:
        paper_type = "pdf"
        pdf_content_dir = os.path.join(args.result_dir, "pdf_content")
        os.makedirs(pdf_content_dir, exist_ok=True)
        md_path = os.path.join(pdf_content_dir, "paper.md")
        if 0 in args.stages and not os.path.exists(md_path):
            print(f"========== Converting PDF to Markdown ==========")
            pdf_start_time = time.time()
            md_content = pdf_to_markdown(args.paper_pdf, pdf_content_dir)
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_content)
            pdf_duration = time.time() - pdf_start_time
            _record_stage_timing(args.result_dir, stage_timings, "pdf_to_markdown", pdf_duration)
            print(f"PDF converted: {pdf_content_dir}")
        paper_root = pdf_content_dir
    else:
        paper_type = "latex"
        paper_root = args.paper_latex_root

    # auto-generate dependent paths if not provided
    script_path = os.path.join(args.result_dir, "script.json")
    slide_image_dir = _slide_dir(args.result_dir, args.slide_backend)
    ppt_save_path = _ppt_path(args.result_dir, args.slide_backend)
    slide_script_path = _slide_script_path(args.result_dir, args.slide_backend)
    suffix = _pipeline_artifact_suffix(args.model_type, args.slide_backend)
    pip_output = root / _suffix_filename(f"5_pip_{args.talking_model}.mp4", suffix)
    client = OpenAI(
        base_url=args.openai_base_url,
        api_key=args.openai_api_key or "EMPTY",
    )
    script_client = _build_script_client(args)
    resolved_script_model = _resolve_script_model(args.script_model, args.local_qwen_model)
    if resolved_script_model != args.script_model:
        print(f"Resolved script model alias: {args.script_model} -> {resolved_script_model}")
    if str(script_client.base_url) != str(client.base_url):
        print("Using a dedicated script endpoint from configuration.")
    save_dependencies_files(str(root / "video_gen.py"), args)

    def _script_json_is_valid(path):
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as _f:
                _data = json.load(_f)
        except Exception:
            return False
        return isinstance(_data, dict)

    if 0 in args.stages and not _script_json_is_valid(script_path):
        if os.path.exists(script_path):
            print(f"Existing {script_path} is not a valid dict-format script; regenerating.")

        print("========== Generate script ==========")
        start_time = time.time()

        content = script_gen(
            script_client,
            model=resolved_script_model,
            prompt_path=args.script_prompt_path,
            tex_dir=paper_root,
            script_path=script_path,
            speech_length=args.speech_length,
            paper_type=paper_type,
        )
        duration = time.time() - start_time
        _record_stage_timing(args.result_dir, stage_timings, "script_gen", duration)
        print("Generate script took", duration, "seconds")

    if 1 in args.stages:
        if args.slide_backend == "ppt":
            from src.slides.draw_ppt import generate_ppt_assets as generate_ppt_via_ppt
        else:
            from src.slides.slide_gen_genai import generate_ppt as generate_ppt_genai

        print("========== Generate slides ==========")
        start_time = time.time()
        os.makedirs(slide_image_dir, exist_ok=True)

        if args.slide_backend == "ppt":
            generate_ppt_via_ppt(
                script_path,
                ppt_save_path,
                slide_image_dir,
                root=paper_root,
                slide_script_path=slide_script_path,
                export_dpi=args.ppt_export_dpi,
            )
        else:
            generate_ppt_genai(
                image_generate_model=args.image_generate_model,
                judge_model=args.judge_model,
                style_model=args.style_model,
                script_path=script_path,
                client=client,
                save_dir=slide_image_dir,
                root=paper_root,
                use_style=not args.no_style,
                slide_action=args.slide_action,
            )
        end_time = time.time()
        duration = end_time - start_time
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("slide_gen", args.model_type, args.slide_backend),
            duration,
        )
        print("Generate slides took", duration, "seconds")

    launcher = str(PROJECT / "jittor-python")

    def run(script, *argv):
        subprocess.run([launcher, "-u", script, *map(str, argv)], check=True)

    sections = json.loads((root / "script.json").read_text())["sections"]
    count = len(sections)
    if args.slide_backend == "ppt":
        for i in range(count):
            (root / "slides").mkdir(exist_ok=True)
            shutil.copy2(
                Path(slide_image_dir) / f"final_{i}.png",
                root / "slides" / f"final_{i}.png",
            )
    if 2 in args.stages:
        if not args.ref_audio:
            raise ValueError("Supply --ref_audio")
        if args.ref_text:
            (root / "reference.txt").write_text(args.ref_text)
        elif not args.resume or not (root / "reference.txt").exists():
            run("src/models/jt_asr.py")
        if args.model_type == "f5":
            if not args.resume and any((root / "speech").glob("*.wav")):
                raise FileExistsError(
                    "Use a fresh result directory or --resume for identical inputs"
                )
            run("src/models/jt_voice.py")
        else:
            run(
                "src/models/innovative_tts_gen.py",
                "--script_path",
                script_path,
                "--speech_save_dir",
                root / "speech",
                "--ref_audio",
                args.ref_audio,
                "--ref_text",
                (root / "reference.txt").read_text(),
                "--backend",
                "s2pro" if args.model_type == "s2pro" else "auto",
            )
    if 3 in args.stages:
        run("src/models/jt_alignment.py")
        run("src/models/jt_verify_audio.py", root)
    if 4 in args.stages:
        from src.cursor_gen import generate

        if not args.resume and any(root.glob("vision_*.npy")):
            raise FileExistsError("Use a fresh result directory or --resume for identical inputs")
        generate(root)
    if 5 in args.stages:
        if not args.ref_img:
            raise ValueError("Supply --ref_img")
        (root / "heads").mkdir(exist_ok=True)
        ditto = Path(args.ditto_root or "ditto-talkinghead").resolve()

        def render_head(item):
            i, device = item
            dest = root / "heads" / f"{i}.mp4"
            if args.resume and dest.exists():
                return
            tmp = dest.with_suffix(".part.mp4")
            cmd = [
                args.ditto_python or launcher,
                "-u",
                str(args.ditto_script or ditto / "inference.py"),
                "--source_path",
                os.path.abspath(args.ref_img),
                "--audio_path",
                str(root / "speech" / f"{i}.wav"),
                "--output_path",
                str(tmp),
            ]
            if args.ditto_data_root:
                cmd.extend(["--data_root", os.path.abspath(args.ditto_data_root)])
            if args.ditto_cfg_pkl:
                cmd.extend(["--cfg_pkl", os.path.abspath(args.ditto_cfg_pkl)])
            tmp.unlink(missing_ok=True)
            subprocess.run(
                cmd,
                check=True,
                cwd=ditto,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device)),
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-xerror",
                    "-v",
                    "error",
                    "-i",
                    str(tmp),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
            tmp.replace(dest)

        from concurrent.futures import ThreadPoolExecutor

        devices = list(dict.fromkeys(args.gpu_list))

        def worker(index):
            for i in range(index, count, len(devices)):
                render_head((i, devices[index]))

        with ThreadPoolExecutor(len(devices)) as pool:
            list(pool.map(worker, range(len(devices))))
        run("src/jt_render.py", root)
        if (root / "speech_verify.json").exists():
            run("src/verification/audit_video.py", root)
        shutil.copyfile(root / "final.mp4", pip_output)
    print("Completed", args.stages, root)
