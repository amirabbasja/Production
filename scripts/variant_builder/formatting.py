"""Only format project-owned code. Preserve the upstream helper bundle verbatim."""

import json
import re
import subprocess


def ruff(data, filename, profile):
    skip = str(profile.skip_magic_trailing_comma).lower()
    result = subprocess.run(
        [
            "ruff",
            "format",
            "--isolated",
            "--no-cache",
            "--target-version",
            "py311",
            "--line-length",
            str(profile.line_length),
            "--config",
            f'format.quote-style="{profile.quote_style}"',
            "--config",
            'format.line-ending="lf"',
            "--config",
            f"format.skip-magic-trailing-comma={skip}",
            "--stdin-filename",
            filename,
            "-",
        ],
        input=data,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError(f"Ruff could not format {filename}")
    return result.stdout


def source(cell):
    value = cell["source"]
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(line, str) for line in value):
        return "".join(value)
    raise ValueError("Invalid notebook cell source")


def opaque(code):
    # IPython shell escapes, help and magics can contain arbitrary non-Python.
    return bool(re.search(r"(?m)^\s*[!%?]|=\s*[!%]|\?{1,2}\s*$", code))


def format_notebook(data, filename, profile):
    book = json.loads(data)
    # Use notebook mode so a final semicolon still suppresses display.
    cells = [
        c for c in book["cells"] if c["cell_type"] == "code" and not opaque(source(c))
    ]
    if cells:
        subset = dict(book, cells=cells)
        result = json.loads(ruff(json.dumps(subset).encode(), filename, profile))
        for old, new in zip(cells, result["cells"], strict=True):
            old["source"] = new["source"]
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    rendered = json.dumps(book, indent=1, ensure_ascii=False) + "\n"
    if re.search(
        r"(?:vless|vmess|trojan|ss)://[^\s\"']+|hf_[a-zA-Z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----",
        rendered,
    ):
        raise ValueError(
            f"Remove embedded credentials from {filename} before packaging"
        )
    return rendered.encode()


def format_stage(stage, paths, profile):
    for name in paths:
        path = stage / name
        if name.startswith("src/work_helpers/"):
            continue
        if path.suffix == ".py":
            path.write_bytes(ruff(path.read_bytes(), name, profile))
        elif path.suffix == ".ipynb":
            path.write_bytes(format_notebook(path.read_bytes(), name, profile))
