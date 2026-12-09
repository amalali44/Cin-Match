"""Local experiment checks require optional ML dependencies, not Java."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ML_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("sklearn", "pyarrow", "numpy"))
if ML_AVAILABLE:
    from recsys.demo import create_sample_run
    from recsys.experiments import run_experiment
    from recsys.model import RecommendationModel

from recsys.cli import main


@unittest.skipUnless(ML_AVAILABLE, "Install .[ml] to run experiment tests")
class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data, self.output = self.root / "data", self.root / "experiment"
        create_sample_run(self.data)

    def test_grid_runs_retains_models_and_selects_validation_winner(self):
        result = run_experiment(self.data, self.output, ranks=[2, 1])
        self.assertEqual(result["trial_count"], 2)
        self.assertFalse(result["test_evaluated"])
        self.assertEqual(result["selection_split"], "validation")
        best = min(result["trials"], key=lambda trial: (trial["metrics"]["rmse"], trial["trial_id"]))
        self.assertEqual(result["best_trial"], best["trial_id"])
        model, _ = RecommendationModel.load(self.output / result["best_model"])
        self.assertTrue(model.recommend(1)["recommendations"])
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), result)
        self.assertTrue((self.output / "report.md").is_file())
        self.assertFalse((self.output / "INCOMPLETE").exists())

    def test_selection_never_opens_test_parquet(self):
        # An unreadable test split must not affect validation-only selection.
        # Source metadata still declares a test count, but no test bytes are read.
        for path in (self.data / "interactions" / "split=test").glob("*.parquet"):
            path.write_bytes(b"deliberately not valid Parquet")
        result = run_experiment(self.data, self.output, ranks=[1])
        self.assertFalse(result["test_evaluated"])

    def test_experiment_refuses_existing_or_nested_outputs(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "new and outside"):
            run_experiment(self.data, self.output, ranks=[1])
        with self.assertRaisesRegex(ValueError, "new and outside"):
            run_experiment(self.data, self.data / "nested", ranks=[1])

    def test_no_validation_is_rejected_without_creating_run(self):
        path = self.data / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["counts"]["splits"]["validation"] = 0
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "nonempty validation"):
            run_experiment(self.data, self.output, ranks=[1])
        self.assertFalse(self.output.exists())

    def test_failure_keeps_incomplete_marker_and_partial_trial(self):
        with patch("recsys.model.evaluate", side_effect=ValueError("evaluation failed")):
            with self.assertRaisesRegex(ValueError, "evaluation failed"):
                run_experiment(self.data, self.output, ranks=[1])
        self.assertTrue((self.output / "INCOMPLETE").exists())
        self.assertTrue((self.output / "trial-001" / "model" / "model.json").exists())
        self.assertFalse((self.output / "summary.json").exists())

    def test_cli_experiment_writes_inspectable_outputs(self):
        with redirect_stdout(io.StringIO()) as stream:
            result = main(["experiment", "--data", str(self.data), "--output", str(self.output),
                           "--ranks", "1", "2", "--objective", "recall_at_k", "--k", "3"])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(stream.getvalue())["direction"], "maximize")

    def test_validation_modification_during_run_is_rejected(self):
        from recsys.model import evaluate
        path = self.data / "manifest.json"
        def changing_evaluation(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            path.write_text(path.read_text() + "\n")
            return result
        with patch("recsys.model.evaluate", side_effect=changing_evaluation):
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                run_experiment(self.data, self.output, ranks=[1])
        self.assertTrue((self.output / "INCOMPLETE").exists())
