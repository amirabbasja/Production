"""Snapshot runtime inputs and publish verified folders or AES archives."""

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from dotenv import dotenv_values
import pyzipper

from .validation import digest

MANIFEST = "build_manifest.json"
PROJECT = "Dristributed_CNN"
ROOT_FILES = {"README.md", "VERSION", "requirements.txt", "train.py", "train.ipynb"}
BIN = "src/workrunner/bin/linux-x86_64/"
NATIVE = {
    "compute_manifest.json",
    "wr-gateway",
    "libnative_cuda.so",
    "libbenchmark_packed.so",
    "libstream_digest.so",
    "libwire_codec.so",
    "libword_codec.so",
}


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", root, *args], stderr=subprocess.DEVNULL
    )


def included(name):
    path = Path(name)
    if any(
        p.startswith(".") or p in {"__pycache__", "venv", "build", "dist"}
        for p in path.parts
    ):
        return False
    return (
        name in ROOT_FILES
        or name == "src/work_helpers/manifest.json"
        or name in {BIN + n for n in NATIVE}
        or (
            name.startswith(("src/workrunner/", "src/work_helpers/python/"))
            and path.suffix in {".py", ".ipynb"}
        )
    )


def snapshot(root, dest):
    source = root / "Main_version"
    tracked = git(source, "ls-files", "-z").decode().split("\0")
    paths = sorted(n for n in tracked if included(n))
    required = (
        ROOT_FILES
        | {BIN + n for n in NATIVE}
        | {
            "src/work_helpers/manifest.json",
            "src/workrunner/__init__.py",
            "src/workrunner/S3_training.py",
        }
    )
    if missing := required.difference(paths):
        raise ValueError(f"Missing tracked runtime inputs: {sorted(missing)}")
    for name in paths:
        src = source / name
        if src.resolve() != src or not src.is_file():
            raise ValueError(f"Expected regular file without symlinks: {name}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        target.chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)
    if not os.access(dest / BIN / "wr-gateway", os.X_OK):
        raise ValueError("wr-gateway must be executable")
    return paths


def inventory(folder, paths):
    return {
        n: dict(sha256=digest(folder / n), mode=(folder / n).stat().st_mode & 0o777)
        for n in paths
    }


def manifest(
    root,
    original,
    stage,
    paths,
    profile,
    version,
    *,
    package_paths=None,
    extra_files=None,
):
    tools = {
        n: importlib.metadata.version(n)
        for n in (
            "pyzipper",
            "python-dotenv",
            "pycryptodomex",
            "cryptography",
            "nbformat",
        )
    }
    tools.update(
        python=platform.python_version(),
        ruff=subprocess.check_output(["ruff", "--version"], text=True).strip(),
    )
    data = dict(
        schema=1,
        source_revision=git(root, "rev-parse", "HEAD").decode().strip(),
        source_modified=bool(
            git(root, "diff", "--name-only", "HEAD", "--", "Main_version")
        ),
        code_version=version,
        profile_id=profile.id,
        profile=profile.manifest_settings(),
        tools=tools,
        source_files=inventory(original, paths),
        files=inventory(stage, paths if package_paths is None else package_paths),
    )
    if extra_files is not None:
        data["extra_files"] = extra_files
    (stage / MANIFEST).write_text(
        json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (stage / MANIFEST).chmod(0o644)


def password(root):
    value = dotenv_values(root / ".env", encoding="utf-8", interpolate=False).get(
        "zip_password"
    )
    if not value or not value.strip():
        raise ValueError("Set zip_password in Production/.env")
    return value.encode("utf-8")


def compare_manifests(actual, expected, *, exact=False):
    if not exact:
        # A later commit can contain exactly the same runtime inputs.
        for field in ("source_revision", "source_modified"):
            actual.pop(field)
            expected.pop(field)
    if actual != expected:
        raise ValueError("Manifest differs from current inputs or tools")


def verify_directory(path, stage, paths, *, exact=False):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Expected a variant directory without symlinks")
    entries = list(path.rglob("*"))
    if any(p.is_symlink() or not (p.is_dir() or p.is_file()) for p in entries):
        raise ValueError("Variant directory contains a link or special file")
    actual = {p.relative_to(path).as_posix() for p in entries}
    expected = {p.relative_to(stage).as_posix() for p in stage.rglob("*")}
    if actual != expected:
        raise ValueError("Unexpected or missing entries in variant directory")
    for name in [*paths, MANIFEST]:
        target, original = path / name, stage / name
        if target.stat().st_mode & 0o777 != original.stat().st_mode & 0o777:
            raise ValueError(f"Variant permissions differ: {name}")
        if name == MANIFEST:
            compare_manifests(
                json.loads(target.read_bytes()),
                json.loads(original.read_bytes()),
                exact=exact,
            )
        elif digest(target) != digest(original):
            raise ValueError(f"Variant content mismatch: {name}")


def publish_directory(path, stage, paths):
    path.parent.mkdir(exist_ok=True)
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError("Variant destination must be a directory without symlinks")
    work = Path(tempfile.mkdtemp(dir=path.parent, prefix=".variant-"))
    pending, backup = work / "new", work / "previous"
    cleanup = True
    try:
        shutil.copytree(stage, pending)
        verify_directory(pending, stage, paths, exact=True)
        replaced = path.exists()
        if replaced:
            path.rename(backup)
        try:
            os.replace(pending, path)
        except OSError:
            if replaced:
                try:
                    os.replace(backup, path)
                except OSError as error:
                    cleanup = False
                    raise RuntimeError(
                        f"Could not restore the previous variant. It remains at {backup}"
                    ) from error
            raise
        return replaced
    finally:
        if cleanup:
            shutil.rmtree(work)


def verify(path, key, stage, paths, *, exact=False):
    with pyzipper.AESZipFile(path) as archive:
        archive.setpassword(key)
        if sorted(archive.namelist()) != sorted([*paths, MANIFEST]):
            raise ValueError("Unexpected, duplicate or missing ZIP entries")
        for item in archive.infolist():
            target = stage / item.filename
            if (
                item.wz_aes_strength != 3
                or item.wz_aes_version != 2
                or not item.flag_bits & 1
                or (item.external_attr >> 16) & 0o777 != target.stat().st_mode & 0o777
            ):
                raise ValueError("Invalid encryption or permissions")
            if item.filename == MANIFEST and not exact:
                actual, expected = (
                    json.loads(archive.read(item)),
                    json.loads(target.read_bytes()),
                )
                compare_manifests(actual, expected)
            elif archive.read(item) != target.read_bytes():
                raise ValueError(f"Archive content mismatch: {item.filename}")


def publish(path, key, stage, paths):
    path.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".variant-") as folder:
        pending = Path(folder) / "release.zip"
        with pyzipper.AESZipFile(
            pending, "w", compression=pyzipper.ZIP_DEFLATED
        ) as archive:
            archive.setpassword(key)
            archive.setencryption(pyzipper.WZ_AES, nbits=256, force_wz_aes_version=2)
            for name in sorted([*paths, MANIFEST]):
                # Fix member timestamps independently of checkout time and timezone.
                info = archive.zipinfo_cls(name, date_time=(2000, 1, 1, 0, 0, 0))
                info.external_attr = (stage / name).stat().st_mode << 16
                info.compress_type = pyzipper.ZIP_DEFLATED
                with (stage / name).open("rb") as src, archive.open(info, "w") as dst:
                    shutil.copyfileobj(src, dst)
        pending.chmod(0o600)
        verify(pending, key, stage, paths, exact=True)
        replaced = path.exists()
        os.replace(pending, path)  # Publish only the fully verified archive.
        return replaced
