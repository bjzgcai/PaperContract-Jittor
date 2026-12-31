#!/usr/bin/env python3
import argparse
import json
import os
import re
from pathlib import Path

from openai import OpenAI


PAPER_MD_CHAR_LIMIT = 60000


REVISION_SYSTEM_PROMPT = """\
You are revising an existing academic presentation video script for a research paper.

You will receive:
1. The original paper content in Markdown (it may be truncated; treat it as the source of truth for paper facts).
2. The current `script.json`.
3. A user revision request describing what should be added or changed.

Your job is to update the existing script JSON in place rather than rewriting it blindly from scratch.

Hard requirements:
- Return ONLY valid JSON. Do not include any prose, comments, or code fences.
- Return a JSON object with this top-level schema:
  {
    "change_plan": {
      "summary": "",
      "strategy": "local_edit|append_slides|rewrite_suffix",
      "affected_old_slide_indices": [0, 1],
      "affected_new_slide_indices": [0, 1],
      "operations": [
        {
          "action": "modify|add|delete",
          "old_slide_index": 3,
          "new_slide_index": 3,
          "chapter": "",
          "reason": ""
        }
      ]
    },
    "script": {
      "title": "",
      "authors": "",
      "institutions": [],
      "sections": [
        {
          "chapter": "",
          "narration": "",
          "visual_text": {
            "caption": "",
            "bullets": [{"content": ""}]
          },
          "visual_elements": {
            "table": [],
            "table_caption": "",
            "image_caption": "",
            "image_path": [],
            "equation": []
          }
        }
      ]
    }
  }
- Keep every array-valued field as an array.
- Keep the script presentation-ready.
- Make the minimum set of edits required to satisfy the revision request.
- Keep the overall duration roughly similar unless the request clearly requires additional content.
- Only add facts that are supported by the provided paper Markdown or already implied by the current script. Do not invent paper facts.
- When you add new content, place it in the most relevant existing section, or insert a small new section only when necessary.
- `affected_*_slide_indices` must list the smallest possible set of changed slides.
- If adding or deleting a slide shifts downstream slide numbering, set `strategy` to `rewrite_suffix` and mark the affected suffix range.
"""


def _looks_like_html(text: str) -> bool:
    stripped = text.lstrip().lower()
    return stripped.startswith("<!doctype html") or stripped.startswith("<html")


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                continue
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return str(content)


def _response_to_text(response) -> str:
    if isinstance(response, str):
        if _looks_like_html(response):
            raise ValueError("Provider returned HTML instead of a chat completion.")
        return response

    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text:
        return output_text

    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        if message is not None:
            text = _content_to_text(getattr(message, "content", None))
            if text:
                return text

    payload = None
    if isinstance(response, dict):
        payload = response
    elif hasattr(response, "model_dump"):
        try:
            payload = response.model_dump()
        except Exception:
            payload = None

    if isinstance(payload, dict):
        output_text = payload.get("output_text")
        if isinstance(output_text, str) and output_text:
            return output_text
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            if isinstance(message, dict):
                text = _content_to_text(message.get("content"))
                if text:
                    return text

    raise TypeError(f"Unsupported chat completion response type: {type(response).__name__}")


def _repair_json_escapes(text: str) -> str:
    chars = []
    in_string = False
    escape = False
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        if not in_string:
            chars.append(ch)
            if ch == '"':
                in_string = True
            i += 1
            continue

        if escape:
            chars.append(ch)
            escape = False
            i += 1
            continue

        if ch == '"':
            chars.append(ch)
            in_string = False
            i += 1
            continue

        if ch != "\\":
            chars.append(ch)
            i += 1
            continue

        nxt = text[i + 1] if i + 1 < n else ""
        nxt2 = text[i + 2] if i + 2 < n else ""
        if (
            nxt == "u"
            and i + 5 < n
            and all(c in "0123456789abcdefABCDEF" for c in text[i + 2 : i + 6])
        ):
            chars.append("\\")
            chars.append("u")
            chars.extend(text[i + 2 : i + 6])
            i += 6
            continue
        if nxt in {'"', "\\", "/"}:
            chars.append("\\")
            chars.append(nxt)
            i += 2
            continue
        if nxt in {"b", "f", "n", "r", "t"} and not nxt2.isalpha():
            chars.append("\\")
            chars.append(nxt)
            i += 2
            continue

        chars.append("\\")
        chars.append("\\")
        if nxt:
            chars.append(nxt)
            i += 2
        else:
            i += 1

    return "".join(chars)


def _load_json_with_repair(text: str):
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        repaired = _repair_json_escapes(text)
        if repaired != text:
            try:
                return json.loads(repaired, strict=False)
            except json.JSONDecodeError:
                pass
        raise


def get_json_from_response(text: str):
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty model response")
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped.strip())
    try:
        return _load_json_with_repair(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if match:
            return _load_json_with_repair(match.group())
        raise


def normalize_script_schema(data: dict) -> dict:
    if not isinstance(data, dict):
        raise TypeError("Revised script must be a JSON object.")

    data.setdefault("title", "")
    data.setdefault("authors", "")
    institutions = data.get("institutions", [])
    if not isinstance(institutions, list):
        institutions = [str(institutions)]
    data["institutions"] = [str(item) for item in institutions]

    sections = data.get("sections", [])
    if not isinstance(sections, list) or not sections:
        raise ValueError("Revised script must contain a non-empty sections array.")

    normalized_sections = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        visual_text = section.get("visual_text") or {}
        if not isinstance(visual_text, dict):
            visual_text = {}
        bullets = visual_text.get("bullets", [])
        normalized_bullets = []
        if isinstance(bullets, list):
            for bullet in bullets:
                if isinstance(bullet, dict):
                    content = str(bullet.get("content", "")).strip()
                else:
                    content = str(bullet).strip()
                if content:
                    normalized_bullets.append({"content": content})
        visual_elements = section.get("visual_elements") or {}
        if not isinstance(visual_elements, dict):
            visual_elements = {}
        normalized_section = {
            "chapter": str(section.get("chapter", "")).strip(),
            "narration": str(section.get("narration", "")).strip(),
            "visual_text": {
                "caption": str(visual_text.get("caption", "")).strip(),
                "bullets": normalized_bullets,
            },
            "visual_elements": {
                "table": visual_elements.get("table", [])
                if isinstance(visual_elements.get("table", []), list)
                else [],
                "table_caption": str(visual_elements.get("table_caption", "")).strip(),
                "image_caption": str(visual_elements.get("image_caption", "")).strip(),
                "image_path": [str(item) for item in visual_elements.get("image_path", [])]
                if isinstance(visual_elements.get("image_path", []), list)
                else [],
                "equation": [str(item) for item in visual_elements.get("equation", [])]
                if isinstance(visual_elements.get("equation", []), list)
                else [],
            },
        }
        normalized_sections.append(normalized_section)

    if not normalized_sections:
        raise ValueError("No valid sections remained after normalization.")

    data["sections"] = normalized_sections
    return data


def _normalize_index_list(values) -> list[int]:
    if not isinstance(values, list):
        return []
    result = []
    for value in values:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if index >= 0:
            result.append(index)
    return sorted(set(result))


def normalize_change_plan(data: dict) -> dict:
    if not isinstance(data, dict):
        data = {}
    normalized_ops = []
    operations = data.get("operations", [])
    if isinstance(operations, list):
        for item in operations:
            if not isinstance(item, dict):
                continue
            old_idx = item.get("old_slide_index")
            new_idx = item.get("new_slide_index")
            try:
                old_idx = None if old_idx is None else int(old_idx)
            except (TypeError, ValueError):
                old_idx = None
            try:
                new_idx = None if new_idx is None else int(new_idx)
            except (TypeError, ValueError):
                new_idx = None
            normalized_ops.append(
                {
                    "action": str(item.get("action", "")).strip() or "modify",
                    "old_slide_index": old_idx,
                    "new_slide_index": new_idx,
                    "chapter": str(item.get("chapter", "")).strip(),
                    "reason": str(item.get("reason", "")).strip(),
                }
            )
    return {
        "summary": str(data.get("summary", "")).strip(),
        "strategy": str(data.get("strategy", "")).strip() or "local_edit",
        "affected_old_slide_indices": _normalize_index_list(
            data.get("affected_old_slide_indices", [])
        ),
        "affected_new_slide_indices": _normalize_index_list(
            data.get("affected_new_slide_indices", [])
        ),
        "operations": normalized_ops,
    }


def normalize_revision_response(data: dict) -> tuple[dict, dict]:
    if not isinstance(data, dict):
        raise TypeError("Revision response must be a JSON object.")

    if "script" in data:
        revised_script = normalize_script_schema(data.get("script", {}))
        change_plan = normalize_change_plan(data.get("change_plan", {}))
        return revised_script, change_plan

    revised_script = normalize_script_schema(data)
    change_plan = normalize_change_plan({})
    return revised_script, change_plan


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        return handle.read()


def load_paper_markdown(
    source_dir: Path, char_limit: int = PAPER_MD_CHAR_LIMIT
) -> tuple[str, bool]:
    paper_path = source_dir / "pdf_content" / "paper.md"
    if not paper_path.is_file():
        raise FileNotFoundError(f"Missing paper markdown: {paper_path}")
    text = read_text(paper_path)
    if len(text) > char_limit:
        return text[:char_limit] + "\n\n[TRUNCATED]", True
    return text, False


def build_revision_prompt(
    script_payload: dict,
    revision_request: str,
    speech_length: int,
    paper_markdown: str,
    paper_truncated: bool,
) -> str:
    section_count = len(script_payload.get("sections", []))
    truncation_note = (
        " (The paper markdown was truncated to fit the prompt budget; rely on the visible portion only.)"
        if paper_truncated
        else ""
    )
    return (
        "Revise the existing academic video `script.json` according to the revision request below, "
        "and explicitly indicate which slides need to be modified or added and which slide index ranges are affected.\n\n"
        "Requirements:\n"
        f"- The current script has about {section_count} sections and targets roughly {speech_length} minutes; "
        "keep the total duration close to this target.\n"
        "- Prefer local edits to existing sections; only add a new section when truly necessary.\n"
        "- In addition to `script`, output a `change_plan` that marks the affected old/new slide indices.\n"
        "- Preserve the full field structure, especially `sections`, `visual_text`, and `visual_elements`.\n"
        "- `table`, `image_path`, and `equation` must always be arrays.\n"
        "- Ground every new fact in the provided paper markdown; do not invent content that is not supported by it.\n"
        "- Return JSON only; no commentary.\n\n"
        "Revision request:\n"
        f"{revision_request.strip()}\n\n"
        f"Original paper markdown (source of truth for paper facts){truncation_note}:\n"
        f"{paper_markdown}\n\n"
        "Current script.json:\n"
        f"{json.dumps(script_payload, ensure_ascii=False, indent=2)}"
    )


def create_json_chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
):
    kwargs = {
        "model": model,
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    try:
        return client.chat.completions.create(
            response_format={"type": "json_object"},
            **kwargs,
        )
    except TypeError:
        return client.chat.completions.create(**kwargs)
    except Exception as exc:
        if "response_format" not in str(exc):
            raise
        return client.chat.completions.create(**kwargs)


def request_repaired_revision_json(
    client: OpenAI,
    model: str,
    malformed_response: str,
    parse_error: Exception,
) -> str:
    repair_prompt = (
        "The previous assistant response was intended to be valid JSON for the required revision schema, "
        "but it failed to parse. Repair it into valid JSON only.\n\n"
        f"Parser error: {parse_error}\n\n"
        "Requirements:\n"
        "- Return JSON only. No prose or markdown fences.\n"
        "- Preserve the original content and structure as much as possible.\n"
        "- Keep the top-level `change_plan` and `script` fields.\n"
        "- Keep every array-valued field as an array.\n"
        "- Only fix JSON validity issues; do not invent new paper facts.\n\n"
        "Malformed response:\n"
        f"{malformed_response}"
    )
    repair_response = create_json_chat_completion(
        client=client,
        model=model,
        temperature=0,
        max_tokens=16384,
        messages=[
            {"role": "system", "content": REVISION_SYSTEM_PROMPT},
            {"role": "user", "content": repair_prompt},
        ],
    )
    return _response_to_text(repair_response)


def revise_script(
    client: OpenAI,
    model: str,
    script_payload: dict,
    revision_request: str,
    speech_length: int,
    paper_markdown: str,
    paper_truncated: bool,
) -> tuple[dict, str]:
    prompt = build_revision_prompt(
        script_payload,
        revision_request,
        speech_length,
        paper_markdown,
        paper_truncated,
    )
    response = create_json_chat_completion(
        client=client,
        model=model,
        temperature=0.1,
        max_tokens=16384,
        messages=[
            {"role": "system", "content": REVISION_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    candidate_text = _response_to_text(response)

    for repair_round in range(3):
        try:
            revised_payload, change_plan = normalize_revision_response(
                get_json_from_response(candidate_text)
            )
            return {"script": revised_payload, "change_plan": change_plan}, candidate_text
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            if repair_round >= 2:
                raise
            print(
                f"[WARN] Revision response parse attempt {repair_round + 1} failed; requesting JSON repair: {exc}"
            )
            candidate_text = request_repaired_revision_json(client, model, candidate_text, exc)

    raise RuntimeError("Revision response repair loop exhausted unexpectedly.")


def load_saved_args(source_dir: Path) -> dict:
    args_path = source_dir / "video_gen.py" / "args.json"
    if not args_path.is_file():
        raise FileNotFoundError(f"Missing saved args: {args_path}")
    return read_json(args_path)


def iter_paper_dirs(data_root: Path, item_glob: str):
    for path in sorted(data_root.glob(item_glob)):
        if path.is_dir():
            yield path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Revise script.json with GPT-4.1 and regenerate downstream artifacts."
    )
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--item_glob", default="*")
    parser.add_argument("--source_variant", default="video")
    parser.add_argument("--target_variant", default="video_revision")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument(
        "--revision_prompt", help="Chinese or English instruction describing what to change."
    )
    prompt_group.add_argument(
        "--revision_prompt_file",
        help="Path to a UTF-8 text file containing the revision instruction.",
    )
    prompt_group.add_argument(
        "--patch", type=Path, help="JSON with one-based edits; no text API needed"
    )
    prompt_group.add_argument("--script", type=Path, help="Complete revised contract")
    parser.add_argument("--slides", type=Path, help="Replacement final_N.png files (zero-based)")
    parser.add_argument("--source", type=Path, help="Single existing Jittor result")
    parser.add_argument("--target", type=Path, help="New output directory")
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--openai_base_url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--openai_api_key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--skip_existing_final", action="store_true")
    return parser.parse_args()


def parse_revision_prompt_blocks(text: str) -> dict[str, str]:
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    prompt_map: dict[str, str] = {}
    for block in blocks:
        lines = [line.rstrip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        paper_name = lines[0].strip()
        prompt_body = "\n".join(lines[1:]).strip()
        if not paper_name or not prompt_body:
            continue
        if paper_name in prompt_map:
            raise ValueError(f"Duplicate revision prompt entry for paper: {paper_name}")
        prompt_map[paper_name] = prompt_body
    return prompt_map


def resolve_revision_prompt(
    args: argparse.Namespace,
) -> tuple[str | None, str | None, dict[str, str] | None]:
    prompt_file = args.revision_prompt_file
    if prompt_file:
        prompt_path = Path(prompt_file).expanduser().resolve()
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Revision prompt file not found: {prompt_path}")
        revision_prompt = read_text(prompt_path).strip()
        prompt_file = str(prompt_path)
        prompt_map = parse_revision_prompt_blocks(revision_prompt)
        if prompt_map:
            return None, prompt_file, prompt_map
    else:
        revision_prompt = (args.revision_prompt or "").strip()
        prompt_file = None

    if not revision_prompt:
        raise ValueError("Revision prompt is empty.")

    return revision_prompt, prompt_file, None


def select_revision_prompt(
    paper_name: str, shared_prompt: str | None, prompt_map: dict[str, str] | None
) -> str:
    if prompt_map is None:
        if shared_prompt is None:
            raise ValueError("Shared revision prompt is missing.")
        return shared_prompt
    try:
        return prompt_map[paper_name]
    except KeyError as exc:
        raise KeyError(f"No revision prompt entry found for paper: {paper_name}") from exc


def main() -> int:
    from src.revision import apply_patch, revise

    args = parse_args()
    if bool(args.source) != bool(args.target):
        raise ValueError("Use --source and --target together")
    if args.source:
        jobs = [(args.source, args.target, args.source.parent.name)]
    else:
        jobs = [
            (d / args.source_variant, d / args.target_variant, d.name)
            for d in iter_paper_dirs(Path(args.data_root).resolve(), args.item_glob)
        ]
    if not jobs:
        raise FileNotFoundError("No matching input directories")
    client = (
        OpenAI(api_key=args.openai_api_key, base_url=args.openai_base_url)
        if args.openai_api_key
        else None
    )
    if not args.patch and not args.script:
        if not client:
            raise ValueError("Use --patch, --script or set OPENAI_API_KEY for free-text revision")
        shared, _, prompts = resolve_revision_prompt(args)
    failed = 0
    for source, target, name in jobs:
        try:
            if (
                args.skip_existing_final
                and (target / "revision_report.json").is_file()
                and (target / "final.mp4").is_file()
            ):
                print("Skipping completed result", target)
                continue
            if target.exists():
                raise FileExistsError(f"Use a new target: {target}")
            saved = load_saved_args(source)
            old = read_json(source / "script.json")
            if args.patch:
                request = read_json(args.patch)
                new = apply_patch(old, request)
            elif args.script:
                request = "Revised contract"
                new = read_json(args.script)
            else:
                request = select_revision_prompt(name, shared, prompts)
                paper, truncated = load_paper_markdown(source)
                result, _ = revise_script(
                    client,
                    args.model,
                    old,
                    request,
                    int(saved.get("speech_length", 5)),
                    paper,
                    truncated,
                )
                new = result["script"]
            revise(source, target, new, saved, args.slides, client, request)
        except Exception as exc:
            if len(jobs) == 1:
                raise
            print(f"[FAIL] {source}: {exc}")
            failed += 1
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
