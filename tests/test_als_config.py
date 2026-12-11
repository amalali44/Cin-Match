import json
import tempfile
import unittest
from pathlib import Path

from recsys.als_config import ALSConfig, artifact_signature, read_run, source_signature


class ALSConfigTests(unittest.TestCase):
    def test_valid_defaults_and_bad_hyperparameters(self):
        ALSConfig().validate()
        for options in ({"rank": 0}, {"rank": 257}, {"iterations": 0}, {"iterations": 101},
                        {"regularization": 0}, {"regularization": float("nan")},
                        {"regularization": float("inf")}, {"seed": -1}, {"blocks": 0}, {"blocks": 1025}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ALSConfig(**options).validate()

    def test_run_requires_completion_and_split_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "completed ETL"):
                read_run(root)
            manifest = {"schema_version": 1, "counts": {"splits": {"train": 1, "validation": 0, "test": 0}}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(read_run(root), manifest)
            (root / "INCOMPLETE").touch()
            with self.assertRaisesRegex(ValueError, "completed ETL"):
                read_run(root)

    def test_source_ignores_holdout_but_detects_training_changes(self):
        # Content bytes are enough for this hashing test; Spark validates the
        # actual Parquet format in integration tests. The large manifest count
        # also confirms ALS provenance has no inherited local-SVD row cap.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps({"schema_version": 1,
                "counts": {"splits": {"train": 300_000, "validation": 1, "test": 0}}}))
            for name in ("interactions/split=train", "interactions/split=validation", "movies"):
                path = root / name
                path.mkdir(parents=True)
                (path / "part.parquet").write_bytes(b"fixture-content")
            before = source_signature(root)
            (root / "interactions/split=validation/part.parquet").write_bytes(b"different-holdout")
            self.assertEqual(source_signature(root), before)
            (root / "interactions/split=train/part.parquet").write_bytes(b"different-training")
            self.assertNotEqual(source_signature(root), before)

    def test_artifact_hashing_excludes_completion_records_and_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.json").write_text("metadata")
            (root / "INCOMPLETE").touch()
            (root / ".part.crc").write_text("filesystem sidecar")
            (root / "part.parquet").write_bytes(b"factor-data")
            self.assertEqual(list(artifact_signature(root)), ["part.parquet"])
