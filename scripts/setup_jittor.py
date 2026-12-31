"""Select the pip cuDNN 8 build in the project venv, even on cuDNN 9 hosts."""

from importlib.metadata import version
from pathlib import Path
import sys
import sysconfig

venv = Path(__file__).resolve().parents[1] / ".venv"
if Path(sys.prefix).resolve() != venv.resolve() or sys.prefix == sys.base_prefix:
    raise SystemExit("Run with .venv/bin/python")
if version("jittor") != "1.3.10.0":
    raise SystemExit("This setup targets Jittor 1.3.10.0")
site = Path(sysconfig.get_path("purelib"))
lib = site / "nvidia/cudnn/lib"
for file in (lib / "libcudnn.so.8", lib.parent / "include/cudnn.h"):
    if not file.is_file():
        raise FileNotFoundError(file)
if not (lib / "libcudnn.so").exists():
    (lib / "libcudnn.so").symlink_to("libcudnn.so.8")
path = site / "jittor/compile_extern.py"
source = path.read_text()
marker = "# PaperContract: use the virtual environment cuDNN"
if marker not in source:
    start = source.index("        cuda_include_name = search_file(")
    end = source.index("        # dynamic link cuda library", start)
    block = source[start : source.index('        if lib_name == "cudnn":', start)]
    block = block.replace(
        'extra_include_path, "/usr/include"',
        'extra_include_path, "/usr/include/x86_64-linux-gnu", "/usr/include"',
    )
    from textwrap import indent

    new = f"""        {marker}
        if lib_name == "cudnn":
            libdir = os.path.join(os.path.dirname(jittor_path), "nvidia/cudnn")
            culib_path = libdir + "/lib/libcudnn.so"
            extra_flags += " -I" + libdir + "/include -L" + libdir + "/lib "
        else:
""" + indent(block, "    ")
    updated = source[:start] + new + source[end:]
    compile(updated, str(path), "exec")
    path.write_text(updated)
