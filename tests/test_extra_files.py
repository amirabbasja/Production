import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from variant_builder import extra_files
from variant_builder.validation import digest


class ExtraFilesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.directory = self.root / "extra_files"
        self.directory.mkdir()
        self.paths = [
            "train.py",
            "VERSION",
            "src/workrunner/config.py",
            "src/work_helpers/python/helper.py",
            "src/workrunner/bin/linux-x86_64/helper",
        ]

    def write(self, name, content=b"payload"):
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def stage(self, name):
        stage = self.root / name
        for relative in self.paths:
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("original")
        return stage

    def test_reproducible_selection_and_spread_without_overwrites(self):
        for index in range(12):
            self.write(f"group-{index}/same.py", str(index).encode())
        # Executable-looking names and duplicate basenames remain passive files.
        for name in ("json.py", "__init__.py", "VERSION", "config.json"):
            self.write(name)
        pool = self.root / "pool"
        names = extra_files.snapshot(self.directory, pool, 9)

        def scatter(stage, seed=42):
            return extra_files.scatter(pool, names, stage, self.paths, 9, seed, 1)

        first_stage = self.stage("first")
        first = scatter(first_stage)
        self.assertEqual(first, scatter(self.stage("repeat")))
        self.assertNotEqual(first, scatter(self.stage("different"), seed=43))
        self.assertEqual(len({entry["source"] for entry in first["files"]}), 9)
        destinations = set()
        for entry in first["files"]:
            target = first_stage / entry["destination"]
            self.assertEqual(
                target.read_bytes(), (self.directory / entry["source"]).read_bytes()
            )
            self.assertEqual(digest(target), entry["sha256"])
            self.assertEqual(target.stat().st_mode & 0o777, 0o644)
            parent, _ = entry["destination"].split(".extra_files/")
            destinations.add(parent)
            self.assertNotIn("work_helpers", parent)
            self.assertNotIn("bin", parent)
        self.assertEqual(destinations, {"", "src/", "src/workrunner/"})
        for name in self.paths:
            self.assertEqual((first_stage / name).read_text(), "original")
        with self.assertRaises(FileExistsError):
            scatter(first_stage)
        for entry in first["files"]:
            self.assertEqual(
                digest(first_stage / entry["destination"]), entry["sha256"]
            )

    def test_hidden_files_caches_and_insufficient_pool(self):
        for name in (
            ".env",
            ".git/config",
            "__pycache__/x.pyc",
            "node_modules/x.js",
            ".gitkeep",
        ):
            self.write(name)
        self.write("nested/example.txt")
        names = extra_files.snapshot(self.directory, self.root / "pool", 1)
        self.assertEqual(names, ("nested/example.txt",))
        with self.assertRaisesRegex(ValueError, "only 1 eligible"):
            extra_files.snapshot(self.directory, self.root / "other", 2)

    def test_invalid_options_links_and_special_files(self):
        for count, seed in ((-1, 0), (True, 0), (1, True), (1, "seed")):
            with self.assertRaises(ValueError):
                extra_files.check_options(count, seed)
        with self.assertRaisesRegex(ValueError, "real directory"):
            extra_files.snapshot(self.root / "missing", self.root / "pool", 1)
        link = self.directory / "link"
        for target in (self.root, self.write("example.txt")):
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "link or special"):
                extra_files.snapshot(self.directory, self.root / "pool", 1)
            link.unlink()
        os.mkfifo(link)
        with self.assertRaisesRegex(ValueError, "link or special"):
            extra_files.snapshot(self.directory, self.root / "pool", 1)
        alias = self.root / "alias"
        alias.symlink_to(self.directory)
        with self.assertRaisesRegex(ValueError, "real directory"):
            extra_files.snapshot(alias, self.root / "pool", 1)

    def test_default_and_existing_pool_locations(self):
        self.assertEqual(extra_files.resolve_directory(self.root), self.directory)
        self.directory.rmdir()
        legacy = self.root / "style_profiles/extraFiles"
        legacy.mkdir(parents=True)
        self.assertEqual(extra_files.resolve_directory(self.root), legacy)
        self.assertEqual(
            extra_files.resolve_directory(self.root, "custom"), self.root / "custom"
        )
        self.directory.mkdir()
        self.assertEqual(extra_files.resolve_directory(self.root), self.directory)

    def test_parent_path(self):
        self.write("example.txt")
        nested = self.root / "nested"
        nested.mkdir()
        names = extra_files.snapshot(nested / "../extra_files", self.root / "pool", 1)
        stage = self.stage("first")
        first = extra_files.scatter(
            self.root / "pool", names, stage, self.paths, 1, 7, 1
        )
        self.assertEqual(first["count"], 1)
        self.assertEqual(first["files"][0]["source"], "example.txt")
