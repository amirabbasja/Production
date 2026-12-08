"""Verify saved folders, deterministic replacement and rollback locally."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_variant import build
from variant_builder import packaging
from variant_builder.profiles import load_profiles

ROOT = Path(__file__).resolve().parents[1]


class DirectoryOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.original = self.root / "Main_version"
        self.paths = packaging.snapshot(ROOT, self.original)
        self.before = packaging.inventory(self.original, self.paths)
        packaging.git(self.root, "init", "-q")
        packaging.git(self.root, "add", "Main_version")
        packaging.git(
            self.root,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        )
        self.profile = load_profiles(ROOT / "style_profiles")[4]

    def tearDown(self):
        self.assertEqual(packaging.inventory(self.original, self.paths), self.before)
        self.assertFalse(list(self.root.glob(".variant-*")))
        self.assertFalse(list((self.root / "Altered_versions").glob(".variant-*")))

    def make(self, **options):
        return build(self.root, self.profile, output_format="directory", **options)

    def test_directory_output_needs_no_password_and_is_reproducible(self):
        self.assertFalse(self.make(dry_run=True).exists())
        folder = self.make()
        self.assertEqual(folder.parent.name, "Altered_versions")
        version = (self.original / "VERSION").read_text().strip()
        self.assertEqual(folder.name, f"4_{version}_Dristributed_CNN")
        self.assertFalse(folder.suffix)
        self.assertFalse((self.root / "Alter_versions").exists())
        self.assertTrue((folder / "train.py").is_file())
        self.assertTrue((folder / packaging.BIN / "wr-gateway").stat().st_mode & 0o111)
        names = [
            p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
        ]
        before = packaging.inventory(folder, names)
        self.make(verify=True)
        (folder / "stale.txt").write_text("remove on replacement")
        with self.assertRaisesRegex(ValueError, "Unexpected or missing"):
            self.make(verify=True)
        self.make()
        self.assertFalse((folder / "stale.txt").exists())
        self.assertEqual(packaging.inventory(folder, names), before)
        (folder / "train.py").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            self.make(verify=True)

    def test_failed_validation_and_install_restore_existing_folder(self):
        folder = self.make()
        marker = folder / "keep.txt"
        marker.write_text("existing contents")
        with patch.object(
            packaging, "verify_directory", side_effect=ValueError("invalid")
        ):
            with self.assertRaisesRegex(ValueError, "invalid"):
                self.make()
        self.assertEqual(marker.read_text(), "existing contents")
        original_replace = os.replace

        def fail_install(src, dest):
            if Path(src).name == "new":
                raise OSError("fixture install error")
            return original_replace(src, dest)

        with patch.object(packaging.os, "replace", side_effect=fail_install):
            with self.assertRaisesRegex(OSError, "fixture install error"):
                self.make()
        self.assertEqual(marker.read_text(), "existing contents")
