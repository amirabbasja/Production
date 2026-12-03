"""Verify replacement commits without credentials or network access."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


NOTEBOOK = Path(__file__).resolve().parents[1] / "upload_helper.ipynb"


class UploadHelperTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.archive = Path(temporary.name) / "project_2_1.zip"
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
                self.assertIn(f"unexpected files: ['{leftover}']", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
