import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from variant_builder import formatting, validation
from variant_builder.profiles import load_profiles

ROOT = Path(__file__).resolve().parents[1]


class EquivalenceTests(unittest.TestCase):
    def test_syntax_and_order(self):
        def tree(code):
            return validation.tree(code, "fixture.py")

        self.assertEqual(tree("del a,b"), tree("del (a,b)"))
        self.assertNotEqual(tree("del a,b"), tree("del b,a"))
        self.assertNotEqual(tree("import a"), tree("import b"))
        self.assertNotEqual(tree("x=a+(b+c)"), tree("x=(a+b)+c"))
        with self.assertRaises(SyntaxError):
            tree("return 1")

    def test_notebook(self):
        cells = [
            dict(
                id="intro",
                cell_type="markdown",
                metadata={"tags": ["keep"]},
                source="# Keep",
            )
        ]
        for i, code in enumerate(
            ["%time f( 1 )", "%%bash\necho ok", "x = !pwd", "x= 1+2;"]
        ):
            cells.append(
                dict(
                    id=str(i),
                    cell_type="code",
                    metadata={},
                    source=code,
                    execution_count=3,
                    outputs=[
                        dict(output_type="stream", name="stdout", text="private output")
                    ],
                )
            )
        data = json.dumps(
            dict(nbformat=4, nbformat_minor=5, metadata={"custom": 1}, cells=cells)
        ).encode()
        result = formatting.format_notebook(
            data, "test.ipynb", load_profiles(ROOT / "style_profiles")[1]
        )
        validation.check_notebook(data, result, "test")
        with self.assertRaisesRegex(ValueError, "embedded credentials"):
            formatting.format_notebook(
                data.replace(b"# Keep", b"ss://private.invalid"),
                "test.ipynb",
                load_profiles(ROOT / "style_profiles")[1],
            )
        self.assertNotIn(b"private output", result)
        self.assertEqual(
            formatting.source(json.loads(result)["cells"][-1]).strip(), "x = 1 + 2;"
        )
        with self.assertRaises(ValueError):
            validation.check_notebook(
                data, result.replace(b"# Keep", b"# Changed"), "test"
            )
        with self.assertRaises(ValueError):
            validation.check_notebook(data, result.replace(b"1 + 2", b"1 + 3"), "test")
