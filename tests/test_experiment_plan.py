import json
from pathlib import Path
import tempfile
import unittest

from twin import ROOT, load_experiment


class ExperimentPlanTests(unittest.TestCase):
    def test_tracks_have_ordered_plans_with_a_runnable_reference(self):
        for name in ("liquid-coating", "retrofit-film", "liquid-film"):
            with self.subTest(name=name):
                experiment, asset, plan = load_experiment(ROOT / f"experiments/{name}.json")
                self.assertEqual(experiment["id"], name)
                self.assertTrue(asset.is_file())
                self.assertEqual([stage["id"] for stage in plan], experiment["stages"])
                self.assertEqual(
                    [stage["id"] for stage in plan if stage["status"] == "runnable"],
                    ["benchmark"],
                )

    def test_downstream_stage_requires_its_producer(self):
        experiment = {
            "schema_version": 1,
            "id": "test",
            "reference_asset": str(ROOT / "assets/film-stack.svg"),
            "stages": ["optics"],
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.json"
            path.write_text(json.dumps(experiment))
            with self.assertRaisesRegex(ValueError, "missing upstream artifacts"):
                load_experiment(path)
