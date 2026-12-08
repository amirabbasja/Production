"""Verify replacement commits without credentials or network access."""

import contextlib
import ast
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import pyzipper
from dotenv import dotenv_values


NOTEBOOK = Path(__file__).resolve().parents[1] / "upload_helper.ipynb"


class UploadHelperTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.archive = Path(temporary.name) / "1_2_project.zip"
        self.archive.write_bytes(b"verified archive fixture")
        self.settings = {
            "archive_name": self.archive.name,
            "project_name": "project",
            "read_token": "test-read",
            "write_token": "test-write",
        }
        self.read_api = Mock()
        self.write_api = Mock()
        self.write_api.whoami.return_value = {"name": "owner"}
        self.read_api.repo_info.return_value = SimpleNamespace(sha="before")
        self.write_api.create_commit.return_value = SimpleNamespace(
            oid="after", commit_url="https://huggingface.co/test-commit"
        )
        self.api_factory = Mock(side_effect=[self.read_api, self.write_api])
        self.add = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
        self.delete = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
        namespace = {
            "Path": Path,
            "HfApi": self.api_factory,
            "CommitOperationAdd": self.add,
            "CommitOperationDelete": self.delete,
            "validate_repo_id": Mock(),
        }
        notebook = json.loads(NOTEBOOK.read_text())
        source = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if "".join(cell["source"]).startswith("def replace_space_contents(")
        )
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)
        self.replace = namespace["replace_space_contents"]

    def run_upload(self, existing, uploaded):
        self.read_api.list_repo_files.side_effect = [existing, uploaded]
        with contextlib.redirect_stdout(io.StringIO()):
            return self.replace(self.archive, self.settings)

    def test_preserves_metadata_and_removes_old_content_atomically(self):
        result = self.run_upload(
            [".gitattributes", "README.md", "old.zip", "nested/file.txt"],
            [".gitattributes", self.archive.name],
        )
        self.assertEqual(result["repo_id"], "owner/project")
        self.assertEqual(
            [call.kwargs["path_in_repo"] for call in self.delete.call_args_list],
            ["README.md", "old.zip", "nested/file.txt"],
        )
        self.add.assert_called_once_with(
            path_in_repo=self.archive.name, path_or_fileobj=str(self.archive)
        )
        self.write_api.create_commit.assert_called_once()
        commit = self.write_api.create_commit.call_args.kwargs
        self.assertEqual(commit["parent_commit"], "before")
        self.assertEqual(commit["revision"], "main")
        self.assertEqual(len(commit["operations"]), 4)
        self.assertEqual(
            self.read_api.list_repo_files.call_args.kwargs["revision"], "after"
        )

    def test_accepts_zip_without_metadata(self):
        self.run_upload([], [self.archive.name])

    def test_accepts_metadata_generated_during_commit(self):
        self.run_upload([], [self.archive.name, ".gitattributes"])

    def test_overwrites_same_archive_without_deleting_it(self):
        self.run_upload([self.archive.name, ".gitattributes"], [self.archive.name])
        self.delete.assert_not_called()
        self.add.assert_called_once()

    def test_missing_archive_reports_filename_and_commit(self):
        with self.assertRaises(RuntimeError) as raised:
            self.run_upload([], [".gitattributes"])
        self.assertIn(f"Missing files: ['{self.archive.name}']", str(raised.exception))
        self.assertIn("/owner/project/tree/after", str(raised.exception))

    def test_rejects_leftover_content_including_nested_metadata(self):
        for leftover in ("old.zip", "README.md", "nested/.gitattributes"):
            with self.subTest(leftover=leftover):
                # Each call constructs two fresh API clients.
                self.api_factory.side_effect = [self.read_api, self.write_api]
                with self.assertRaises(RuntimeError) as raised:
                    self.run_upload([], [self.archive.name, ".gitattributes", leftover])
                self.assertIn(
                    f"unexpected files: ['{leftover}']", str(raised.exception)
                )


class UploadArchiveTests(unittest.TestCase):
    def test_local_archive_overwrite_occurs_only_after_verification(self):
        notebook = json.loads(NOTEBOOK.read_text())
        source = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if "".join(cell["source"]).startswith("def build_encrypted_zip(")
        )
        namespace = dict(Path=Path, tempfile=tempfile, pyzipper=pyzipper)
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(folder)
            original = root / "selected-folder"
            original.mkdir()
            (original / "train.py").write_text("new payload")
            (original / ".extra_files").mkdir()
            (original / ".extra_files/extra.py").write_text("pass")
            (original / "empty").mkdir()
            (root / "Main_version").mkdir()
            (root / "Main_version/train.py").write_text("wrong source")
            output = root / "Alter_versions"
            output.mkdir()
            archive = output / "4_5_fixture.zip"
            archive.write_bytes(b"old archive")
            settings = dict(
                root=root,
                source_dir=original,
                archive_name=archive.name,
                zip_password=b"fixture",
            )
            self.assertEqual(namespace["build_encrypted_zip"](settings), archive)
            with pyzipper.AESZipFile(archive) as zipped:
                self.assertEqual(
                    zipped.read("train.py", pwd=b"fixture"), b"new payload"
                )
                self.assertEqual(
                    zipped.read(".extra_files/extra.py", pwd=b"fixture"), b"pass"
                )
                self.assertIn("empty/", zipped.namelist())
            verified = archive.read_bytes()
            with patch.object(pyzipper.AESZipFile, "testzip", return_value="train.py"):
                with self.assertRaisesRegex(RuntimeError, "ZIP verification failed"):
                    namespace["build_encrypted_zip"](settings)
            self.assertEqual(archive.read_bytes(), verified)
            self.assertFalse(list(output.glob(".upload-*")))

    def test_source_directory_is_required_and_controls_version(self):
        notebook = json.loads(NOTEBOOK.read_text())
        code = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell.get("id") == "settings"
        )
        functions = ast.Module(
            body=[
                node
                for node in ast.parse(code).body
                if isinstance(node, ast.FunctionDef)
            ],
            type_ignores=[],
        )
        import re

        namespace = dict(
            Path=Path, re=re, dotenv_values=dotenv_values, validate_repo_id=Mock()
        )
        exec(compile(functions, str(NOTEBOOK), "exec"), namespace)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scripts").mkdir()
            (root / "scripts/check_version.py").touch()
            (root / ".env").write_text(
                "zip_password=fixture\nhuggingface_4_read=read-fixture\nhuggingface_4_write=write-fixture\n"
            )
            (root / "Main_version").mkdir()
            (root / "Main_version/VERSION").write_text("999\n")
            chosen = root / "selected"
            chosen.mkdir()
            (chosen / "VERSION").write_text("7\n")
            load = namespace["load_upload_settings"]
            with self.assertRaisesRegex(ValueError, "Set source_dir"):
                load("project", None, 4, source_dir=None, production_dir=root)
            with self.assertRaisesRegex(ValueError, "existing directory"):
                load("project", None, 4, source_dir="missing", production_dir=root)
            settings = load(
                "project", None, 4, source_dir="selected", production_dir=root
            )
            self.assertEqual(settings["source_dir"], chosen)
            self.assertEqual(settings["archive_name"], "4_7_project.zip")


if __name__ == "__main__":
    unittest.main()
