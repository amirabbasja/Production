import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import pyzipper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_variant import build, inputs
from variant_builder import packaging
from variant_builder.profiles import load_profiles
from variant_builder.validation import digest

ROOT = Path(__file__).resolve().parents[1]


def hashes(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in root.rglob("*")
        if p.is_file()
    }


def cpu_result(root):
    # Optional runtime integration. Only tiny CPU matrices, no worker launch.
    return subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """
import sys
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'src'))
from workrunner.S3_training import run_S3_training
from workrunner.protocol import load_official_helpers
load_official_helpers(root/'src/work_helpers')
from S5_base.noisy_gemm import NoisyGemm
import torch
a=torch.tensor([[1,2],[-3,4]],dtype=torch.int8)
e=torch.eye(2,dtype=torch.int8)
x,y=NoisyGemm(noise_rank=2).noise_A(a,e,e,e)
print(x.tolist(),y.tolist(),x.dtype,y.dtype)
""",
            str(root),
        ],
        cwd=root,
    )


class PackageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "Main_version"
        packaging.snapshot(ROOT, self.source)
        for args in [
            ("init", "-q"),
            ("add", "-f", "Main_version"),
            (
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                "fixture",
            ),
        ]:
            packaging.git(self.root, *args)
        (self.root / ".env").write_text("zip_password='fixture-${literal}'\n")
        self.key = b"fixture-${literal}"
        for name in [
            "config.json",
            ".env",
            "scratch.py",
            "src/workrunner/local.py",
            "src/__pycache__/cache.pyc",
        ]:
            path = self.source / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("excluded")
        self.profiles = load_profiles(ROOT / "style_profiles")
        self.before = hashes(self.source)

    def tearDown(self):
        self.assertEqual(hashes(self.source), self.before)
        self.assertFalse(list(self.root.glob(".variant-*")))

    def extract(self, path, folder):
        with pyzipper.AESZipFile(path) as archive:
            with self.assertRaises(RuntimeError):
                archive.read("VERSION", pwd=b"wrong")
            archive.setpassword(self.key)
            self.assertTrue(
                archive.getinfo(packaging.BIN + "wr-gateway").external_attr >> 16
                & 0o111
            )
            archive.extractall(folder)
        files = hashes(folder)
        self.assertNotIn("config.json", files)
        self.assertNotIn(".env", files)
        self.assertNotIn("src/workrunner/local.py", files)
        self.assertTrue(
            {"train.py", "train.ipynb", "VERSION", "requirements.txt"} <= files.keys()
        )
        self.assertFalse(any("__pycache__" in n for n in files))
        manifest = json.loads((folder / packaging.MANIFEST).read_text())
        files.pop(packaging.MANIFEST)
        self.assertEqual(files, {n: d["sha256"] for n, d in manifest["files"].items()})
        return manifest

    def test_profiles_extract_and_repeat(self):
        styles = set()
        for i, p in self.profiles.items():
            path = build(self.root, p)
            folder = self.root / str(i)
            manifest = self.extract(path, folder)
            self.assertEqual(manifest["profile_id"], i)
            self.assertEqual(
                path.name, f"{i}_{manifest['code_version']}_Dristributed_CNN.zip"
            )
            styles.add(digest(folder / "src/workrunner/config.py"))
            if i == 1:
                path.write_bytes(b"previous archive to replace")
                self.assertEqual(build(self.root, p), path)
                self.check_upload_selection(path)
                self.extract(build(self.root, p), self.root / "repeat")
                self.assertEqual(hashes(folder), hashes(self.root / "repeat"))
                build(self.root, p, verify=True)
        self.assertEqual(len(styles), len(self.profiles))

    def check_upload_selection(self, path):
        book = json.loads((ROOT / "upload_helper.ipynb").read_text())
        code = next(
            "".join(c["source"])
            for c in book["cells"]
            if "".join(c["source"]).startswith("def upload_directory(")
        )
        settings = dict(root=self.root, archive_name=path.name, zip_password=self.key)
        upload = Mock()
        ns = dict(
            load_upload_settings=Mock(return_value=settings),
            replace_space_contents=upload,
            pyzipper=pyzipper,
            build_encrypted_zip=Mock(return_value=path),
        )
        exec(code.split("upload_result =")[0], ns)
        ns["upload_directory"](packaging.PROJECT, None, 1, source_dir=self.root / "1")
        ns["load_upload_settings"].assert_called_once_with(
            packaging.PROJECT,
            None,
            1,
            source_dir=self.root / "1",
            production_dir=None,
        )
        upload.assert_called_once_with(
            path, settings, namespace=None, private_space=True
        )

    @unittest.skipUnless(
        all(
            importlib.util.find_spec(m)
            for m in ("torch", "numpy", "loguru", "pydantic")
        ),
        "optional worker dependencies unavailable",
    )
    def test_cpu_matrix_and_worker_import(self):
        expected = cpu_result(self.source)
        self.assertIn(
            b"[[2, 2], [-3, 5]] [[1, 2], [-3, 4]] torch.int8 torch.int32", expected
        )
        for i, p in self.profiles.items():
            folder = self.root / str(i)
            self.extract(build(self.root, p), folder)
            self.assertEqual(cpu_result(folder), expected)

    def test_failure_and_dry_run(self):
        (self.root / ".env").unlink()
        self.assertFalse(build(self.root, self.profiles[1], dry_run=True).exists())
        with patch(
            "build_variant.formatting.format_stage",
            side_effect=lambda stage, *args: (
                stage / "src/workrunner/config.py"
            ).write_text("pass"),
        ):
            with self.assertRaisesRegex(ValueError, "syntax tree"):
                build(self.root, self.profiles[1])
        self.assertFalse((self.root / "Alter_versions").exists())

    def test_failed_archive_validation_never_publishes(self):
        with patch.object(packaging, "verify", side_effect=ValueError("corrupt")):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                build(self.root, self.profiles[1])
        self.assertFalse(list((self.root / "Alter_versions").iterdir()))

    def test_failed_overwrite_preserves_existing_archive(self):
        output = self.root / "Alter_versions"
        output.mkdir()
        version = (self.source / "VERSION").read_text().strip()
        path = output / f"4_{version}_Dristributed_CNN.zip"
        path.write_bytes(b"original release")
        with patch.object(packaging, "verify", side_effect=ValueError("corrupt")):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                build(self.root, self.profiles[4])
        self.assertEqual(path.read_bytes(), b"original release")
        self.assertEqual(list(output.iterdir()), [path])

    def test_extra_files_extract_repeat_and_verify(self):
        pool = self.root / "extra_files"
        pool.mkdir()
        for index in range(8):
            (pool / f"example-{index}.py").write_text(
                f"raise RuntimeError('do not import {index}')"
            )
        pool_before = hashes(pool)
        options = dict(extra_files=5, extra_seed=42)
        path = build(self.root, self.profiles[1], **options)
        version = (self.source / "VERSION").read_text().strip()
        self.assertEqual(path.name, f"1_{version}_Dristributed_CNN.zip")
        first = self.root / "first"
        manifest = self.extract(path, first)
        extras = manifest["extra_files"]
        self.assertEqual((extras["count"], extras["seed"]), (5, 42))
        self.assertEqual(len(extras["files"]), 5)
        for entry in extras["files"]:
            self.assertEqual(
                (first / entry["destination"]).read_bytes(),
                (pool / entry["source"]).read_bytes(),
            )
        if all(
            importlib.util.find_spec(m)
            for m in ("torch", "numpy", "loguru", "pydantic")
        ):
            self.assertEqual(cpu_result(first), cpu_result(self.source))
        build(self.root, self.profiles[1], verify=True, **options)
        with self.assertRaisesRegex(
            ValueError, "ZIP entries|Manifest|content mismatch"
        ):
            build(
                self.root, self.profiles[1], verify=True, extra_files=5, extra_seed=43
            )
        path.rename(self.root / "previous.zip")
        self.extract(
            build(self.root, self.profiles[1], **options), self.root / "repeat"
        )
        self.assertEqual(hashes(first), hashes(self.root / "repeat"))
        self.assertEqual(hashes(pool), pool_before)

    def test_extra_pool_is_snapshotted_and_failure_cleans_up(self):
        pool = self.root / "extra_files"
        pool.mkdir()
        (pool / "config.py").write_text("original payload")
        with inputs(self.root, extra_files=1, extra_seed=7) as source:
            (pool / "config.py").write_text("later edit")
            path = build(self.root, self.profiles[1], source=source)
            folder = self.root / "extracted"
            manifest = self.extract(path, folder)
            target = folder / manifest["extra_files"]["files"][0]["destination"]
            self.assertEqual(target.read_text(), "original payload")
        with patch.object(packaging, "verify", side_effect=ValueError("corrupt")):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                build(self.root, self.profiles[2], extra_files=1)
        self.assertEqual((pool / "config.py").read_text(), "later edit")
        self.assertEqual(list((self.root / "Alter_versions").iterdir()), [path])
