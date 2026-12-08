import ast
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import nbformat

from .formatting import opaque, source


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree(code, name, notebook=False):
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT if notebook else 0
    compile(code, name, "exec", flags, dont_inherit=True)
    node = compile(code, name, "exec", flags | ast.PyCF_ONLY_AST, dont_inherit=True)
    # Ruff wraps long del lists. Python deletes these names left to right
    # in either spelling. Keep attributes, subscripts and nested targets strict.
    for statement in ast.walk(node):
        if isinstance(statement, ast.Delete) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Tuple) and all(
                isinstance(e, ast.Name) for e in target.elts
            ):
                statement.targets = target.elts
    return ast.dump(node, include_attributes=False)


def check_notebook(before, after, name):
    old, new = json.loads(before), json.loads(after)
    for book in (old, new):
        try:
            nbformat.validate(copy.deepcopy(book))
        except Exception:
            raise ValueError(f"Invalid notebook schema: {name}") from None
    if (
        old["nbformat"] != 4
        or not isinstance(old["metadata"], dict)
        or not isinstance(old["cells"], list)
    ):
        raise ValueError(f"Invalid notebook: {name}")
    ids = set()
    for i, (a, b) in enumerate(zip(old["cells"], new["cells"], strict=True)):
        label = f"{name} cell {i + 1}"
        if a["cell_type"] not in ("raw", "markdown", "code") or not isinstance(
            a["metadata"], dict
        ):
            raise ValueError(f"Invalid {label}")
        if old["nbformat_minor"] >= 5:
            if not a["id"] or a["id"] in ids:
                raise ValueError(f"Invalid ID in {label}")
            ids.add(a["id"])
        x, y = source(a), source(b)
        if a["cell_type"] == "code":
            if opaque(x):
                if x != y:
                    raise ValueError(f"IPython syntax changed in {label}")
            elif tree(x, label, True) != tree(y, label, True):
                raise ValueError(f"Python changed in {label}")
            a.update(source=b["source"], outputs=[], execution_count=None)
    if old != new:
        raise ValueError(f"Notebook structure or metadata changed: {name}")


def probe(root, fixture):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).with_name("probe.py")),
            str(root),
            str(fixture),
        ],
        cwd=fixture.parent,
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        raise ValueError(
            "Offline import/config/computation check failed. Check build dependencies and Linux x86-64 native libraries."
        )
    return result.stdout


def validate(original, stage, paths, temp):
    for name in paths:
        a, b = original / name, stage / name
        if name.endswith(".py"):
            if tree(a.read_bytes(), name) != tree(b.read_bytes(), name):
                raise ValueError(f"Python syntax tree changed: {name}")
        elif name.endswith(".ipynb"):
            check_notebook(a.read_bytes(), b.read_bytes(), name)
        elif digest(a) != digest(b):
            raise ValueError(f"Asset changed: {name}")
    for manifest in stage.glob("src/workrunner/bin/*/compute_manifest.json"):
        for name, expected in json.loads(manifest.read_bytes())["artifacts"].items():
            if name != Path(name).name or digest(manifest.parent / name) != expected:
                raise ValueError("Native artifact checksum mismatch")
    fixture = temp / "config.json"
    fixture.write_text(
        json.dumps(
            dict(
                version=1,
                S3=dict(host="localhost"),
                vpn=dict(link="ss://fixture.invalid"),
            )
        )
    )
    if probe(original, fixture) != probe(stage, fixture):
        raise ValueError("Offline results differ")
