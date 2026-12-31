"""Dependency-aware revision of F5/Ditto results. File indices are zero-based."""

from collections import defaultdict, deque
from pathlib import Path
from copy import deepcopy
import json, os, shutil, subprocess, sys
from src.verification.verify_clean_run import digest, require

PROJECT = Path(__file__).resolve().parents[1]
ARTIFACTS = {
    "slide": "slides/final_{}.png",
    "speech": "speech/{}.wav",
    "alignment": "words_{}.json",
    "vision": "vision_{}.npy",
    "cursor": "cursor_{}.json",
    "head": "heads/{}.mp4",
    "subtitles": "render/{}.ass",
    "render": "render/{}.mp4",
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def apply_patch(script, patch):
    out = deepcopy(script)
    seen = set()
    for edit in patch["edits"]:
        page = edit["page"]
        if type(page) != int or not 1 <= page <= len(out["sections"]) or page in seen:
            raise ValueError("Specify each one-based page number once")
        seen.add(page)
        fields = set(edit) - {"page"}
        if not fields or fields - {"chapter", "narration", "visual_text", "visual_elements"}:
            raise ValueError("Unsupported or empty section edit")
        out["sections"][page - 1].update({k: edit[k] for k in fields})
    return out


def plan(old, new, replacements=()):
    src, dst = old["sections"], new["sections"]
    if not dst or any(
        not all(isinstance(s.get(k), str) and s[k].strip() for k in ("chapter", "narration"))
        for s in dst
    ):
        raise ValueError("Each section needs a chapter and narration")

    def key(s):
        return json.dumps(s, sort_keys=True)

    # Match identical sections first, including moves and repeated pages.
    pools = defaultdict(deque)
    for j, s in enumerate(src):
        pools[key(s)].append(j)
    mapping = []
    for s in dst:
        q = pools[key(s)]
        mapping.append(q.popleft() if q else None)
    free = {j for q in pools.values() for j in q}
    for i, s in enumerate(dst):
        if mapping[i] is not None:
            continue
        options = [
            j
            for j in free
            if src[j]["chapter"] == s["chapter"] or src[j]["narration"] == s["narration"]
        ]
        j = min(options, key=lambda j: (abs(i - j), j)) if options else (i if i in free else None)
        if j is not None:
            mapping[i] = j
            free.remove(j)
    changes = {k: [] for k in ARTIFACTS}
    for i, (s, j) in enumerate(zip(dst, mapping)):
        before = src[j] if j is not None else {}
        visual = (
            j is None
            or i in replacements
            or (j == 0) != (i == 0)
            or any(s.get(k) != before.get(k) for k in ("chapter", "visual_elements", "visual_text"))
            or (
                i == 0
                and any(old.get(k) != new.get(k) for k in ("title", "authors", "institutions"))
            )
        )
        audio = before.get("narration") != s["narration"]
        render = visual or audio or i != j or len(src) != len(dst)
        for kind, dirty in dict(
            slide=visual,
            vision=visual,
            speech=audio,
            alignment=audio,
            head=audio,
            cursor=audio or visual,
            subtitles=render,
            render=render,
        ).items():
            if dirty:
                changes[kind].append(i)
    return mapping, changes


def prepare(source, target, old, new, mapping, changes):
    verify = read(source / "speech_verify.json")
    rows = []
    reused = {}
    for folder in ("slides", "speech", "heads", "render"):
        (target / folder).mkdir(parents=True, exist_ok=True)
    for i, j in enumerate(mapping):
        for k, pattern in ARTIFACTS.items():
            if i in changes[k]:
                continue
            orig = source / pattern.format(j)
            dest = target / pattern.format(i)
            require(orig.is_file() and orig.stat().st_size > 0, str(orig))
            shutil.copy2(orig, dest)
            reused[pattern.format(i)] = dict(source=pattern.format(j), sha256=digest(orig))
        if i in changes["speech"]:
            rows.append(None)
        else:
            row = dict(verify[j], slide=i)
            require(
                row["narration"] == new["sections"][i]["narration"],
                "Mismatched speech verification",
            )
            rows.append(row)
    write(target / "speech_verify.json", rows)
    write(target / "script.source.json", old)
    write(target / "script.json", new)
    shutil.copy2(source / "reference.txt", target / "reference.txt")
    shutil.copytree(source / "pdf_content", target / "pdf_content")
    return reused


def revise(source, target, new, settings, images=None, client=None, request=None):
    source, target = source.resolve(), target.resolve()
    require(
        not target.exists() and not target.is_relative_to(source),
        "Use a fresh destination outside the source",
    )
    require(
        settings["model_type"] == "f5" and settings["talking_model"] == "ditto",
        "Requires Jittor F5/Ditto results",
    )
    old = read(source / "script.json")
    replacements = {}
    for i in range(len(new["sections"])):
        if images and (images / f"final_{i}.png").is_file():
            image = images / f"final_{i}.png"
            original = source / "slides" / image.name
            if not original.exists() or digest(original) != digest(image):
                replacements[i] = image
    mapping, changes = plan(old, new, replacements)
    if not changes["render"] and old == new:
        print("No changes. Source retained.")
        return
    need_api = set(changes["slide"]) - set(replacements)
    if need_api and client is None:
        raise ValueError(
            f"Provide --slides with new final_N.png or an image API for indices {sorted(need_api)}"
        )
    if need_api and settings.get("slide_backend", "genai") != "genai":
        raise ValueError("Supply replacement PNGs for non-GenAI slides")
    if not (source / "final.mp4").is_file():
        raise FileNotFoundError(source / "final.mp4")
    if (source / "original_run.json").exists():
        baseline = read(source / "original_run.json")
        require(
            baseline["sha256"] == digest(source / "final.mp4"),
            "Source video differs from verified run",
        )
        for name in ("ref_audio", "ref_img"):
            require(
                digest(Path(settings[name])) == baseline["inputs"][name],
                "Changed reference: " + name,
            )
    require(not sys.flags.optimize, "Verification needs Python assertions")
    target.mkdir(parents=True)
    with (target / "preflight.log").open("w") as log:
        subprocess.run(
            [sys.executable, "scripts/download_models.py", "--check"], check=True, cwd=PROJECT, stdout=log
        )
    reused = prepare(source, target, old, new, mapping, changes)
    settings = dict(settings, result_dir=str(target), resume=False, reuse_api=None)
    write(target / "video_gen.py/args.json", settings)
    meta = {
        "source_sha256": digest(source / "final.mp4"),
        "original_pages": len(old["sections"]),
        "source_page_for_target": [None if j is None else j + 1 for j in mapping],
        "regenerated_pages": {k: [i + 1 for i in v] for k, v in changes.items()},
        "reused": reused,
        "request": request,
    }
    write(target / "revision_plan.json", meta)
    print("Revision plan (one-based)", meta["regenerated_pages"], flush=True)
    for i, image in replacements.items():
        shutil.copy2(image, target / ARTIFACTS["slide"].format(i))
    if need_api:
        from src.slides.slide_gen_genai import generate_ppt

        generate_ppt(
            str(target / "script.json"),
            client,
            image_generate_model=settings["image_generate_model"],
            style_model=settings["style_model"],
            judge_model=settings["judge_model"],
            save_dir=str(target / "slides"),
            root=str(target / "pdf_content"),
            use_style=not settings.get("no_style", False),
            slide_action=settings.get("slide_action", "auto"),
        )
    for i in changes["slide"]:
        require((target / ARTIFACTS["slide"].format(i)).is_file(), f"Missing new slide {i + 1}")
    env = dict(
        os.environ,
        JT_RESULT=str(target),
        RESULT_DIR=str(target),
        JT_AUDIT=str(target / "runtime.jsonl"),
        JT_STRICT_ORIGINAL="1",
        JT_STREAM_WEIGHTS="1",
        NVIDIA_TF32_OVERRIDE="0",
        JITTOR_DEVICE="cuda",
        OPENBLAS_NUM_THREADS="1",
        JT_SEED=str(settings.get("tts_seed", 42)),
        JT_REF_AUDIO=str(Path(settings["ref_audio"]).resolve()),
        CUDA_VISIBLE_DEVICES=os.getenv("GPU_LIST", str(settings["gpu_list"][0])).split(",")[0],
    )
    if not env.get("nvcc_path"):
        env.pop("nvcc_path", None)

    def run(name, pages, *args, cwd=PROJECT):
        print("Run", name, [i + 1 for i in pages], flush=True)
        subprocess.run(
            [PROJECT / "jittor-python", "-u", name, *args],
            cwd=cwd,
            check=True,
            env=dict(env, JT_REVISION_PAGES=json.dumps(pages)),
        )

    if changes["speech"]:
        run("src/models/jt_voice.py", changes["speech"])
        run("src/models/jt_alignment.py", changes["alignment"])
        run("src/models/jt_verify_audio.py", changes["speech"], target)
    if changes["vision"]:
        run("src/models/jt_vision.py", changes["vision"])
    if changes["cursor"]:
        run("src/models/jt_cursor.py", changes["cursor"])
    for i in changes["head"]:
        tmp = target / "heads" / f"{i}.part.mp4"
        run(
            "inference.py",
            [i],
            "--source_path",
            Path(settings["ref_img"]).resolve(),
            "--audio_path",
            target / "speech" / f"{i}.wav",
            "--output_path",
            tmp,
            cwd=PROJECT / "ditto-talkinghead",
        )
        subprocess.run(
            ["ffmpeg", "-nostdin", "-xerror", "-v", "error", "-i", tmp, "-f", "null", "-"],
            check=True,
        )
        tmp.replace(target / "heads" / f"{i}.mp4")
    run("src/jt_render.py", changes["render"], target)
    run("src/verification/audit_video.py", [], target)
    from src.revision_audit import verify_revision

    verify_revision(source, target)
    shutil.copyfile(target / "final.mp4", target / "5_pip_ditto.mp4")
    print("Revision complete", target / "final.mp4")
