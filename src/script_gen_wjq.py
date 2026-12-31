# Author: jingqiwu2020@163.com
"""
Script Generation
"""

import json
import os
import re
import sys


from pathlib import Path


from src.banana_util import ACADEMIC_SYSTEM_MSG, client_generation, safe_json_loads


DEFAULT_SCRIPT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LOCAL_QWEN_ALIASES = {"qwen", "qwen2.5", "qwen2_5", "local_qwen", "local_qwen2.5"}


def find_all_tex_files(root_dir):
    tex_files = []

    # Collect all tex files first
    tex_file_paths = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith(".tex"):
                tex_file_paths.append(os.path.join(dirpath, filename))

    # Exit if no tex files found
    if not tex_file_paths:
        print("❌ Error: No .tex files found in the directory.")
        sys.exit(1)

    # Process each tex file
    for full_path in tex_file_paths:
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Remove LaTeX comments (% to end of line, but not \%)
            content = re.sub(r"(?<!\\)%[^\n]*", "", content)

            # Remove lines unrelated to content (definitions, preamble commands, etc.)
            irrelevant_patterns = re.compile(
                r"^\s*\\("
                r"newcommand|renewcommand|providecommand|def|edef|gdef|xdef|let|"
                r"usepackage|RequirePackage|documentclass|LoadClass|"
                r"setlength|setcounter|addtolength|settowidth|settoheight|"
                r"geometry|pagestyle|pagenumbering|thispagestyle|"
                r"bibliographystyle|bibliography|"
                r"newtheorem|newenvironment|renewenvironment|"
                r"DeclareMathOperator|DeclareRobustCommand|"
                r"makeatletter|makeatother|"
                r"input|include(?!graphics)"
                r")[\s\[{]"
            )
            filtered_lines = [
                line for line in content.splitlines() if not irrelevant_patterns.match(line)
            ]
            content = "\n".join(filtered_lines)

            # Check for image paths in tex file and remove content with missing images
            # Common LaTeX image commands: \includegraphics{path}, \includegraphics[options]{path}
            image_patterns = [
                r"\\includegraphics(?:\[.*?\])?\{([^}]+)\}",
                r"\\pgfimage(?:\[.*?\])?\{([^}]+)\}",
            ]

            for pattern in image_patterns:
                for match in reversed(list(re.finditer(pattern, content))):
                    img_path = match.group(1).strip()

                    possible_paths = [img_path]
                    if not any(
                        img_path.endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".pdf", ".eps"]
                    ):
                        possible_paths.extend(
                            [
                                img_path + ".png",
                                img_path + ".jpg",
                                img_path + ".jpeg",
                                img_path + ".pdf",
                                img_path + ".eps",
                            ]
                        )

                    path_exists = any(
                        os.path.exists(os.path.join(root_dir, p)) for p in possible_paths
                    )

                    if not path_exists:
                        print(
                            f"⚠️ Image not found in {full_path}: {img_path}, removing related content"
                        )
                        match_start = match.start()
                        # Try to remove enclosing figure/wrapfigure environment
                        removed = False
                        for env in ["figure", "wrapfigure"]:
                            fig_begin = content.rfind(f"\\begin{{{env}", 0, match_start)
                            if fig_begin != -1:
                                fig_end = content.find(f"\\end{{{env}}}", match_start)
                                if fig_end != -1:
                                    fig_end += len(f"\\end{{{env}}}")
                                    content = content[:fig_begin] + content[fig_end:]
                                    removed = True
                                    break
                        if not removed:
                            # Just remove the line containing the command
                            line_start = content.rfind("\n", 0, match_start) + 1
                            line_end = content.find("\n", match.end())
                            line_end = line_end if line_end != -1 else len(content)
                            content = content[:line_start] + content[line_end:]

            tex_files.append(content)

        except Exception as e:
            print(f"⚠️ Skip {full_path}: {e}")
            continue

    return tex_files


def find_md_content(root_dir):
    """Read paper.md from root_dir (generated from PDF conversion)."""
    md_path = os.path.join(root_dir, "paper.md")
    if not os.path.isfile(md_path):
        print(f"❌ Error: No paper.md found in {root_dir}")
        sys.exit(1)
    with open(md_path, "r", encoding="utf-8") as f:
        return f.read()


def script_gen(
    client,
    model,
    prompt_path,
    tex_dir,
    script_path,
    speech_length=3,
    slides_per_min=4,
    MAX_RETRY=5,
    paper_type="latex",
):
    with open(prompt_path, "r", encoding="utf-8") as f_prompt:
        templete_prompt = f_prompt.read()
    root_dir = Path(tex_dir)
    all_relative_paths = [
        str(file.relative_to(root_dir)) for file in root_dir.rglob("*") if file.is_file()
    ]

    if paper_type == "pdf":
        paper_content = find_md_content(tex_dir)
        content_label = "This is the markdown content for paper:"
    else:
        tex_list = find_all_tex_files(tex_dir)
        paper_content = "\n".join(tex_list)
        content_label = "This is the latex code for paper:"

    print(f"\nNote: The maximum number of chapters is {slides_per_min * speech_length}.")
    main_inference_prompt = [
        templete_prompt,
        f"\nNote: The maximum number of chapters is {slides_per_min * speech_length}. The speech contains {130 * speech_length} words."
        f"{content_label}",
        paper_content,
        "The file pathes in the project are: \n{}".format(str(all_relative_paths)),
    ]

    main_inference_prompt = "\n".join(map(str, main_inference_prompt))
    for attempt in range(MAX_RETRY):
        try:
            if (
                model.lower() in LOCAL_QWEN_ALIASES
                or model.lower() == DEFAULT_SCRIPT_HF_MODEL.lower()
            ):
                from src.models.jt_qwen import Qwen

                if attempt == 0:
                    decoder = Qwen()
                content = decoder.generate(main_inference_prompt, ACADEMIC_SYSTEM_MSG)
            else:
                content = client_generation(client, model, main_inference_prompt)
            # --- 1. 识别并截取从 '{' 开始的内容 ---
            start_index = content.find("{")

            if start_index == -1:
                continue
            else:
                # 只保留从第一个 '{' 到结尾的内容
                json_content = content[start_index:]

                # 修复非法转义序列，避免 json.loads 报 escape error
                # 先把所有 \\ 临时替换，处理单个 \ 的非法转义，再还原
                # 合法转义: \" \\ \/ \b \f \n \r \t \uXXXX
                def fix_escapes(s):
                    result = []
                    i = 0
                    while i < len(s):
                        if s[i] == "\\":
                            if i + 1 < len(s):
                                next_c = s[i + 1]
                                if next_c in ('"', "\\", "/", "b", "f", "n", "r", "t"):
                                    result.append(s[i : i + 2])
                                    i += 2
                                elif (
                                    next_c == "u"
                                    and i + 5 < len(s)
                                    and all(c in "0123456789abcdefABCDEF" for c in s[i + 2 : i + 6])
                                ):
                                    result.append(s[i : i + 6])
                                    i += 6
                                else:
                                    result.append("\\\\")
                                    i += 1
                            else:
                                result.append("\\\\")
                                i += 1
                        else:
                            result.append(s[i])
                            i += 1
                    return "".join(result)

                json_content = fix_escapes(json_content)

                data = safe_json_loads(json_content)
                if data is None:
                    raise ValueError("Failed to parse JSON from model output.")
                if not isinstance(data, dict):
                    raise ValueError(
                        f"Model output parsed as {type(data).__name__}, expected dict "
                        "(likely truncated JSON — increase max_new_tokens)."
                    )

                with open(script_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                return
        except Exception as exc:
            print(
                f"Script generation attempt {attempt + 1}/{MAX_RETRY} failed ({type(exc).__name__})"
            )
            if attempt + 1 == MAX_RETRY:
                raise RuntimeError(
                    "Script generation failed. Check provider settings and the JSON response."
                ) from exc
    raise ValueError("The provider did not return a script object")
