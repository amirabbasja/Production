"""Exercise the notebook controls and its local builder integration."""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import nbformat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from variant_builder import packaging
from variant_builder.validation import digest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "alter_version_helper.ipynb"


class AlterVersionNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = nbformat.read(NOTEBOOK, as_version=4)
        cls.cells = {cell.id: cell for cell in cls.book.cells}

    def execute(self, cell_id, namespace):
        exec(
            compile(self.cells[cell_id].source, f"{NOTEBOOK}#{cell_id}", "exec"),
            namespace,
        )

    def namespace(self):
        # Notebook settings belong to the user. Keep test inputs isolated so
        # editing those settings cannot enable installations or real releases.
        namespace = dict(
            production_dir=None,
            build_python=None,
            install_dependencies=False,
            profile_id=1,
            build_all=False,
            extra_files_count=0,
            extra_seed=0,
            extra_files_dir=None,
            dry_run=True,
        )
        self.execute("helpers", namespace)
        return namespace

    def skeleton(self, root):
        (root / "scripts").mkdir(parents=True)
        (root / "scripts/build_variant.py").touch()
        (root / "Main_version").mkdir()
        (root / "Main_version/VERSION").write_text("5\n")
        (root / "style_profiles").mkdir()

    def test_schema_and_python_cells(self):
        nbformat.validate(self.book)
        for cell in self.book.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(NOTEBOOK), "exec")

    def test_root_detection_and_venv_interpreter(self):
        namespace = self.namespace()
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            root = parent / "Production"
            self.skeleton(root)
            for cwd in (parent, root, root / "scripts"):
                with patch.object(Path, "cwd", return_value=cwd):
                    self.assertEqual(namespace["find_production_root"](), root)
            self.assertEqual(namespace["find_production_root"](root), root)
            with self.assertRaises(ValueError):
                namespace["find_production_root"](parent)
            interpreter = root / ".venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            self.assertEqual(namespace["choose_build_python"](root), interpreter)

    def test_options_and_subprocess_environment(self):
        namespace = self.namespace()
        arguments = namespace["build_arguments"](1, False, 10, 42, "pool with spaces")
        self.assertEqual(
            arguments,
            [
                "--profile",
                "1",
                "--output-format",
                "directory",
                "--extra-files",
                "10",
                "--extra-seed",
                "42",
                "--extra-dir",
                "pool with spaces",
            ],
        )
        self.assertEqual(namespace["build_arguments"](1, True, 0, 0, None)[0], "--all")
        for values in (
            (True, False, 0, 0, None),
            (1, "False", 0, 0, None),
            (1, False, -1, 0, None),
        ):
            with self.assertRaises(ValueError):
                namespace["build_arguments"](*values)
        python = Path(sys.executable)
        with (
            patch.object(namespace["subprocess"], "run") as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run.return_value.returncode = 0
            run.return_value.stdout = run.return_value.stderr = ""
            namespace["run_builder"](ROOT, python, arguments)
            self.assertEqual(
                run.call_args.args[0],
                [str(python), "-B", str(ROOT / "scripts/build_variant.py"), *arguments],
            )
            self.assertTrue(
                run.call_args.kwargs["env"]["PATH"].startswith(
                    str(python.parent) + os.pathsep
                )
            )
            self.assertEqual(
                run.call_args.kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1"
            )
            run.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "code 1"):
                namespace["run_builder"](ROOT, python, arguments)
            run.return_value.returncode = 2
            run.return_value.stderr = "build_variant.py: error: Profile ID 99 is unavailable. Available IDs are 1, 2, 3, 4."
            with self.assertRaisesRegex(RuntimeError, "Profile ID 99 is unavailable"):
                namespace["run_builder"](ROOT, python, arguments)

    def test_unavailable_profile_reports_id_and_available_choices(self):
        namespace = self.namespace()
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(RuntimeError) as raised:
                namespace["run_builder"](
                    ROOT, Path(sys.executable), ["--profile", "99", "--dry-run"]
                )
        self.assertIn("Profile ID 99 is unavailable", str(raised.exception))
        self.assertIn("Available IDs are 1, 2, 3, 4", str(raised.exception))

    def test_verification_retains_successful_settings_and_clears_failed_build(self):
        namespace = self.namespace()
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(directory)
            self.skeleton(root)
            calls = []
            namespace.update(
                ROOT=root,
                BUILD_PYTHON=Path(sys.executable),
                dry_run=False,
                run_builder=lambda *args: calls.append(args),
            )
            self.execute("build", namespace)
            built_arguments = tuple(calls[-1][2])
            namespace.update(profile_id=2, extra_files_count=17, extra_seed=99)
            self.execute("verify", namespace)
            self.assertEqual(calls[-1][2], [*built_arguments, "--verify"])

            def fail(*args):
                raise RuntimeError("fixture failure")

            namespace["run_builder"] = fail
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                self.execute("build", namespace)
            self.assertIsNone(namespace["last_build"])
            with self.assertRaisesRegex(RuntimeError, "successfully"):
                self.execute("verify", namespace)

    def test_notebook_build_verify_and_overwrite_with_extra_files(self):
        namespace = self.namespace()
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            root = Path(directory).resolve()
            original = root / "Main_version"
            paths = packaging.snapshot(ROOT, original)
            before = packaging.inventory(original, paths)
            shutil.copytree(
                ROOT / "scripts",
                root / "scripts",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            (root / "style_profiles").mkdir()
            for path in (ROOT / "style_profiles").glob("*.toml"):
                shutil.copyfile(path, root / "style_profiles" / path.name)
            packaging.git(root, "init", "-q")
            packaging.git(root, "add", "Main_version")
            packaging.git(
                root,
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                "fixture",
            )
            pool = root / "extra_files"
            pool.mkdir()
            for name in ("json.py", "example.txt", "sample.py"):
                (pool / name).write_text("unexecuted payload\n")
            namespace.update(production_dir=root, extra_files_count=2, extra_seed=42)
            for cell in ("setup", "list-profiles", "build", "verify"):
                self.execute(cell, namespace)
            self.assertFalse((root / "Alter_versions").exists())
            self.assertFalse((root / "Altered_versions").exists())
            namespace["dry_run"] = False
            self.execute("build", namespace)
            self.execute("verify", namespace)
            folders = list((root / "Altered_versions").iterdir())
            self.assertEqual(len(folders), 1)
            folder = folders[0]
            version = (original / "VERSION").read_text().strip()
            self.assertEqual(folder.name, f"1_{version}_Dristributed_CNN")
            manifest_path = folder / "build_manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            self.assertEqual(manifest["profile_id"], 1)
            self.assertEqual(manifest["extra_files"]["count"], 2)
            self.assertEqual(manifest["extra_files"]["seed"], 42)
            self.assertTrue((folder / "train.py").is_file())
            self.assertTrue(
                (folder / packaging.BIN / "wr-gateway").stat().st_mode & 0o111
            )
            previous = digest(manifest_path)
            namespace["extra_seed"] = 43
            self.execute("build", namespace)
            self.execute("verify", namespace)
            self.assertNotEqual(digest(manifest_path), previous)
            manifest = json.loads(manifest_path.read_bytes())
            self.assertEqual(manifest["extra_files"]["seed"], 43)
            self.assertFalse((root / "Alter_versions").exists())
            self.assertEqual(packaging.inventory(original, paths), before)
            self.assertFalse(list(root.glob(".variant-*")))
