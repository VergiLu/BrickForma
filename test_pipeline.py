from pathlib import Path
import json, tempfile, unittest, sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "algorithms"), str(ROOT / "evaluation")]
import assemble_one, bricks, refine, gravity_audit, train
from assemblies import parse_ldr
from paper_common import pooled
from prepare_paper_inputs import validated_views


class Tests(unittest.TestCase):
    def test_refine(self):
        parts, _ = bricks.parse("1x1 (0,0,0)\n1x1 (1,0,0)\n1x1 (0,0,1)")
        cells, _ = refine.normalize(parts)
        self.assertEqual(len(refine.brick_stud_components(parts)), 2)
        result, _ = refine.solve(cells, 5)
        self.assertTrue(refine.independent_audit(result, cells)["passed"])
        self.assertEqual(len(result), 2)
        with tempfile.TemporaryDirectory() as path:
            bricks.export(path, "out", result)
            text = (Path(path) / "out.ldr").read_text()
            stems = {
                line.split()[-1].split(".")[0]
                for line in text.splitlines()
                if line.startswith("1 ")
            }
            obj = parse_ldr(text, SimpleNamespace(stem_to_id=stems), {})
            self.assertEqual(len(obj["instances"]), 2)

    def test_convert(self):
        with tempfile.TemporaryDirectory() as path:
            src = Path(path) / "src.json"
            src.write_text(
                json.dumps(
                    {
                        "voxels": [
                            dict(x=x, y=0, z=0, color=[10, 20, 30]) for x in range(4)
                        ]
                    }
                )
            )
            self.assertTrue(
                assemble_one.run_model(src, Path(path) / "out")["validation"]["passed"]
            )

    def test_split(self):
        with tempfile.TemporaryDirectory() as path:
            src = Path(path) / "pairs"
            src.write_text(
                "".join(
                    json.dumps(dict(model_id=i, caption=str(j))) + "\n"
                    for i in range(10)
                    for j in range(5)
                )
            )
            groups, a, b = train.split(src, 42)
            self.assertFalse(set(a) & set(b))
            self.assertEqual(sum(len(groups[k]) for k in b), 5)

    def test_views(self):
        self.assertEqual(pooled([0.1] * 7 + [0.8])["max_score"], 0.8)
        with self.assertRaises(ValueError):
            validated_views(dict(sample_id="a", view_paths=["a"] * 8), ROOT)

    def test_gravity(self):
        parts, _ = bricks.parse("1x1 (0,0,0)")
        report = gravity_audit.audit([dict(parts[0], color=1)], {(0, 0, 0): 1})
        self.assertEqual(report["status"], "gravity_equilibrium_passed")


if __name__ == "__main__":
    unittest.main()
