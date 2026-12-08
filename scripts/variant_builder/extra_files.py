"""Select and scatter inert payload files without changing the runtime tree."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat

from .validation import digest

ALGORITHM = "sha256-v1"
PAYLOAD_DIRECTORY = ".extra_files"
EXCLUDED = {"__pycache__", "node_modules", "venv", "build", "dist"}


def check_options(count, seed):
    if type(count) is not int or count < 0:
        raise ValueError("--extra-files must be a nonnegative integer")
    if type(seed) is not int:
        raise ValueError("--extra-seed must be an integer")


def resolve_directory(root, directory=None):
    if directory is not None:
        path = Path(directory)
        return path if path.is_absolute() else root / path
    path = root / "extra_files"
    if not path.exists() and not path.is_symlink():
        legacy = root / "style_profiles" / "extraFiles"
        if legacy.is_dir():
            return legacy
    return path


def snapshot(directory, destination, count):
    """Capture the eligible pool once so all profiles read the same inputs."""
    directory = Path(os.path.abspath(directory))
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Extra file directory must be a real directory: {directory}")
    if directory.resolve() != directory.absolute():
        raise ValueError("Extra file directory must not traverse symlinks")
    names = []
    for parent, directories, files in os.walk(directory, onerror=_walk_error):
        directories[:] = sorted(
            name
            for name in directories
            if not name.startswith(".") and name not in EXCLUDED
        )
        for name in [*directories, *sorted(files)]:
            if name.startswith(".") or name in EXCLUDED:
                continue
            path = Path(parent) / name
            mode = path.lstat().st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise ValueError(
                    f"Extra file pool contains a link or special file: {path.name}"
                )
            if stat.S_ISREG(mode):
                names.append(path.relative_to(directory).as_posix())
    if count > len(names):
        raise ValueError(
            f"Requested {count} extra files, but only {len(names)} eligible files are available"
        )
    for name in sorted(names):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directory / name, target)
        target.chmod(0o644)
    return tuple(sorted(names))


def _walk_error(error):
    raise error


def _rank(seed, profile_id, purpose, name):
    value = json.dumps([ALGORITHM, seed, profile_id, purpose, name], ensure_ascii=True)
    return hashlib.sha256(value.encode("ascii")).digest(), name


def scatter(pool, names, stage, runtime_paths, count, seed, profile_id):
    """Keep payloads outside importable code and integrity-protected bundles."""
    check_options(count, seed)
    if count > len(names):
        raise ValueError("Not enough extra files in the captured pool")
    selected = sorted(names, key=lambda name: _rank(seed, profile_id, "select", name))[
        :count
    ]
    directories = {"."}
    for name in runtime_paths:
        for parent in Path(name).parents:
            if "work_helpers" not in parent.parts and "bin" not in parent.parts:
                directories.add(parent.as_posix())
    ordered = sorted(
        directories, key=lambda name: _rank(seed, profile_id, "place", name)
    )
    entries = []
    for index, name in enumerate(selected):
        relative = (
            Path(ordered[index % len(ordered)]) / PAYLOAD_DIRECTORY / name
        ).as_posix()
        target = stage / relative
        # The stage is isolated. Never replace a source file or another payload.
        target.parent.mkdir(parents=True, exist_ok=True)
        with (pool / name).open("rb") as source, target.open("xb") as output:
            shutil.copyfileobj(source, output)
        target.chmod(0o644)
        expected = digest(pool / name)
        if digest(target) != expected:
            raise ValueError(f"Extra file content changed during staging: {name}")
        entries.append(dict(source=name, destination=relative, sha256=expected))
    return dict(algorithm=ALGORITHM, count=count, seed=seed, files=entries)
