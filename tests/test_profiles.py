from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from variant_builder.profiles import load_profiles
from variant_builder.formatting import ruff

ROOT = Path(__file__).resolve().parents[1]


class ProfileTests(unittest.TestCase):
    def test_defaults(self):
        profiles = load_profiles(ROOT / "style_profiles")
        self.assertEqual(
            [profiles[i].name for i in (1, 2, 3)],
            ["standard", "compact", "descriptive"],
        )
        self.assertEqual(set(profiles), set(range(1, 14)))
        self.assertEqual(profiles[4].name, "classic_double")
        self.assertEqual(profiles[5].name, "narrow")
        self.assertLess(profiles[3].line_length, profiles[1].line_length)
        self.assertLess(profiles[1].line_length, profiles[2].line_length)

    def test_quote_choices_and_legacy_manifest(self):
        profiles = load_profiles(ROOT / "style_profiles")
        self.assertNotIn("quote_style", profiles[1].manifest_settings())
        self.assertEqual(profiles[4].manifest_settings()["quote_style"], "double")
        mixed = b"""a = 'one'\nb = "two"\n"""
        self.assertEqual(ruff(mixed, "sample.py", profiles[8]), mixed)
        self.assertEqual(
            ruff(mixed, "sample.py", profiles[4]), mixed.replace(b"'", b'"')
        )
        self.assertEqual(
            ruff(mixed, "sample.py", profiles[1]), mixed.replace(b'"', b"'")
        )

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "a.toml"
            text = (ROOT / "style_profiles/01_standard.toml").read_text()
            for bad in [
                text + 'quote_style = "invalid"\n',
                text + "rename = true\n",
                text.replace("100", "321"),
                text.replace("false", "1"),
                *(text.replace("id = 1", f"id = {v}") for v in ("true", "0")),
            ]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    load_profiles(root)
            path.write_text(text)
            (root / "b.toml").write_text(text.replace("standard", "other"))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_profiles(root)
