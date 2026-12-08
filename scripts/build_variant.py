#!/usr/bin/env python3
"""Build local style variants without modifying the runtime checkout."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
import tempfile

from check_version import read_version
from variant_builder import extra_files as extras
from variant_builder import formatting, packaging, validation
from variant_builder.profiles import load_profiles

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def inputs(root, *, extra_files=0, extra_seed=0, extra_dir=None):
    extras.check_options(extra_files, extra_seed)
    if (root / "Main_version").is_symlink():
        raise ValueError("Source directory must not be a symlink")
    with tempfile.TemporaryDirectory(dir=root, prefix=".variant-") as folder:
        original = Path(folder) / "Main_version"
        paths = packaging.snapshot(root, original)
        version = read_version(Path(folder), None)
        pool = Path(folder) / "extra_files"
        names = ()
        if extra_files:
            directory = extras.resolve_directory(root, extra_dir)
            names = extras.snapshot(directory, pool, extra_files)
        yield original, paths, version, pool, names, extra_files, extra_seed


def build(
    root,
    profile,
    *,
    dry_run=False,
    verify=False,
    source=None,
    extra_files=0,
    extra_seed=0,
    extra_dir=None,
    output_format="zip",
):
    if output_format not in {"zip", "directory"}:
        raise ValueError("output_format must be zip or directory")
    if source is None:
        with inputs(
            root, extra_files=extra_files, extra_seed=extra_seed, extra_dir=extra_dir
        ) as snapshot:
            return build(
                root,
                profile,
                dry_run=dry_run,
                verify=verify,
                source=snapshot,
                output_format=output_format,
            )
    original, paths, version, pool, names, extra_files, extra_seed = source
    output = root / (
        "Altered_versions" if output_format == "directory" else "Alter_versions"
    )
    if output.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    with tempfile.TemporaryDirectory(dir=original.parent) as folder:
        temp = Path(folder)
        stage = temp / "stage"
        suffix = ".zip" if output_format == "zip" else ""
        path = output / f"{profile.id}_{version}_{packaging.PROJECT}{suffix}"
        shutil.copytree(original, stage)
        formatting.format_stage(stage, paths, profile)
        extra_manifest = None
        package_paths = list(paths)
        if extra_files:
            extra_manifest = extras.scatter(
                pool, names, stage, paths, extra_files, extra_seed, profile.id
            )
            package_paths.extend(
                entry["destination"] for entry in extra_manifest["files"]
            )
        validation.validate(original, stage, paths, temp)
        packaging.manifest(
            root,
            original,
            stage,
            paths,
            profile,
            version,
            package_paths=package_paths,
            extra_files=extra_manifest,
        )
        if not dry_run:
            if output_format == "directory":
                if verify:
                    packaging.verify_directory(path, stage, package_paths)
                elif packaging.publish_directory(path, stage, package_paths):
                    print(f"Replaced existing variant directory {path.name}")
            else:
                key = packaging.password(root)
                if verify:
                    packaging.verify(path, key, stage, package_paths)
                elif packaging.publish(path, key, stage, package_paths):
                    print(f"Replaced existing release {path.name}")
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--list", action="store_true")
    select.add_argument("--profile", type=int)
    select.add_argument("--all", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="stage and validate without saving output",
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="compare existing release to a fresh local build",
    )
    parser.add_argument(
        "--output-format",
        choices=("zip", "directory"),
        default="zip",
        help="save an encrypted ZIP in Alter_versions or a folder in Altered_versions (default: zip)",
    )
    parser.add_argument(
        "--extra-files",
        type=int,
        default=0,
        metavar="N",
        help="scatter N distinct files from the extra file pool (default: 0)",
    )
    parser.add_argument(
        "--extra-seed",
        type=int,
        default=0,
        metavar="SEED",
        help="seed for reproducible file selection and placement (default: 0)",
    )
    parser.add_argument(
        "--extra-dir",
        type=Path,
        metavar="PATH",
        help="extra file pool, relative to Production or absolute (default: extra_files, then style_profiles/extraFiles)",
    )
    args = parser.parse_args()
    try:
        extras.check_options(args.extra_files, args.extra_seed)
        profiles = load_profiles(ROOT / "style_profiles")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.list:
        for p in profiles.values():
            comma = (
                "ignore trailing commas"
                if p.skip_magic_trailing_comma
                else "respect trailing commas"
            )
            print(
                f"{p.id} {p.name} ({p.line_length} columns, quotes={p.quote_style}, {comma})"
            )
        return 0
    if args.profile is not None and args.profile not in profiles:
        available = ", ".join(str(profile_id) for profile_id in profiles)
        parser.error(
            f"Profile ID {args.profile} is unavailable. Available IDs are {available}. Use --list for names."
        )
    try:
        with inputs(
            ROOT,
            extra_files=args.extra_files,
            extra_seed=args.extra_seed,
            extra_dir=args.extra_dir,
        ) as source:
            return run_profiles(profiles, args, source)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def run_profiles(profiles, args, source):
    failed = False
    for p in profiles.values():
        if args.profile is not None and p.id != args.profile:
            continue
        try:
            path = build(
                ROOT,
                p,
                dry_run=args.dry_run,
                verify=args.verify,
                source=source,
                output_format=args.output_format,
            )
            action = (
                "validated (dry run)"
                if args.dry_run
                else "verified"
                if args.verify
                else "built"
            )
            detail = (
                f"; {args.extra_files} extra files, seed={args.extra_seed}"
                if args.extra_files
                else ""
            )
            print(f"{p.name}: {action} {path}{detail}")
        except Exception as exc:
            # Avoid dumping subprocess output, notebook source or credentials.
            reason = (
                str(exc)
                if isinstance(exc, (FileExistsError, FileNotFoundError, ValueError))
                else type(exc).__name__
            )
            print(f"{p.name}: failed ({reason})", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
