"""Opt-in distributed ALS integration tests; no Python workers are required."""

import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("RECSYS_RUN_SPARK_TESTS") == "1", "Spark integration tests are opt-in")
class SparkALSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession
        from recsys.als_config import ALSConfig
        from recsys.spark_model import train_als

        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.data, cls.output = cls.root / "data", cls.root / "model"
        cls.spark = (SparkSession.builder.master("local[2]").appName("ALSIntegrationTests")
                     .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "2")
                     .getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.addClassCleanup(cls.spark.stop)
        cls.data.mkdir()
        # Validation deliberately contains all three cold-start situations:
        # new movie, new user, and both new. Only (user 1, movie 3) is warm.
        # SQL VALUES stays in the JVM and avoids Python worker requirements.
        frame = cls.spark.sql("""
            SELECT * FROM VALUES
              (1,1,4.0,'train'), (1,2,3.5,'train'),
              (2,1,3.0,'train'), (2,3,4.0,'train'),
              (3,2,4.5,'train'), (3,4,3.0,'train'),
              (1,3,5.0,'validation'), (2,5,4.5,'validation'),
              (99,2,4.0,'validation'), (99,5,3.5,'validation'),
              (1,4,4.5,'test')
            AS ratings(userId,movieId,rating,split)
        """)
        frame.write.partitionBy("split").parquet(str(cls.data / "interactions"))
        cls.spark.sql("""
            SELECT * FROM VALUES (1,'One'), (2,'Two'), (3,'Three'), (4,'Four'), (5,'Five')
            AS movies(movieId,title)
        """).write.parquet(str(cls.data / "movies"))
        manifest = {"schema_version": 1, "counts": {"splits": {"train": 6, "validation": 4, "test": 1}}}
        (cls.data / "manifest.json").write_text(json.dumps(manifest))
        cls.report = train_als(cls.spark, cls.data, cls.output, ALSConfig(rank=2, iterations=2, blocks=2))

    def test_fit_reload_and_seen_item_exclusion(self):
        from recsys.spark_model import load_als, recommend_als
        model, saved = load_als(self.spark, self.output)
        self.assertEqual(model.rank, 2)
        self.assertEqual(saved, self.report)
        self.assertEqual(saved["training"]["rows"], 6)
        self.assertFalse((self.output / "INCOMPLETE").exists())
        # User 1 has already rated movies 1 and 2. Movie 5 is catalog-only, so
        # the complete eligible recommendation set must be exactly {3, 4}.
        result = recommend_als(self.spark, self.output, 1, 10)
        self.assertEqual(result["strategy"], "als")
        self.assertEqual({r["movie_id"] for r in result["recommendations"]}, {3, 4})
        self.assertTrue(all(math.isfinite(r["score"]) and r["title"] for r in result["recommendations"]))

    def test_new_user_fallback_is_training_popularity(self):
        from recsys.spark_model import recommend_als
        result = recommend_als(self.spark, self.output, 999, 4)
        self.assertEqual(result["strategy"], "popularity_fallback")
        self.assertEqual([row["movie_id"] for row in result["recommendations"]], [2, 1, 3, 4])

    def test_evaluation_retains_all_cold_start_rows(self):
        from recsys.spark_model import evaluate_als, load_als
        result = evaluate_als(self.spark, self.data, self.output)
        self.assertEqual(result["holdout_rows"], 4)
        self.assertEqual(result["warm_rows"], 1)
        self.assertEqual(result["cold_rows"], 3)
        self.assertEqual(result["warm_prediction_coverage"], 0.25)
        # Hand-check all-row RMSE, including new user, new movie, and both cold.
        model, _ = load_als(self.spark, self.output)
        warm_prediction = model.transform(self.spark.sql("SELECT 1 AS userId, 3 AS movieId")).first().prediction
        clipped = min(5.0, max(0.5, warm_prediction))
        global_mean = self.report["training"]["global_mean"]
        expected = math.sqrt(((clipped - 5)**2 + (global_mean - 4.5)**2 + (4.0 - 4.0)**2 + (global_mean - 3.5)**2) / 4)
        self.assertAlmostEqual(result["metrics"]["als_rmse_with_fallback"], expected, places=5)
        self.assertEqual(evaluate_als(self.spark, self.data, self.output, "test")["warm_prediction_coverage"], 1.0)

    def test_input_changes_and_existing_outputs_are_rejected(self):
        from recsys.als_config import ALSConfig
        from recsys.spark_model import evaluate_als, train_als
        with self.assertRaisesRegex(ValueError, "already exists"):
            train_als(self.spark, self.data, self.output, ALSConfig())
        path = self.data / "manifest.json"
        original = path.read_text()
        try:
            path.write_text(original + "\n")
            with self.assertRaisesRegex(ValueError, "source differs"):
                evaluate_als(self.spark, self.data, self.output)
        finally:
            path.write_text(original)

    def test_completely_cold_holdout_has_null_warm_rmse(self):
        from recsys.spark_model import evaluate_als
        # A copied run retains its relative content signature. Replace only
        # validation rows, preserving its declared count and all training bytes.
        copied = self.root / "cold-holdout"
        shutil.copytree(self.data, copied)
        self.spark.sql("""
            SELECT * FROM VALUES (99,5,4.0), (100,5,4.5), (101,5,3.0), (102,5,5.0)
            AS ratings(userId,movieId,rating)
        """).write.mode("overwrite").parquet(str(copied / "interactions" / "split=validation"))
        result = evaluate_als(self.spark, copied, self.output)
        self.assertEqual(result["warm_prediction_coverage"], 0.0)
        self.assertEqual(result["cold_rows"], 4)
        self.assertIsNone(result["metrics"]["als_warm_rmse"])
        self.assertTrue(math.isfinite(result["metrics"]["als_rmse_with_fallback"]))

    def test_train_holdout_pair_overlap_is_rejected(self):
        from recsys.spark_model import evaluate_als
        copied = self.root / "overlapping-holdout"
        shutil.copytree(self.data, copied)
        # (1,1) is already a training interaction. Keep the holdout count correct
        # so this test specifically reaches the pair-overlap leakage check.
        self.spark.sql("""
            SELECT * FROM VALUES (1,1,5.0), (2,5,4.5), (99,2,4.0), (99,5,3.5)
            AS ratings(userId,movieId,rating)
        """).write.mode("overwrite").parquet(str(copied / "interactions" / "split=validation"))
        with self.assertRaisesRegex(ValueError, "overlaps training"):
            evaluate_als(self.spark, copied, self.output)

    def test_artifact_tampering_and_partial_models_are_rejected(self):
        # Restore modified artifacts in finally so tests are order-independent.
        from recsys.spark_model import load_als
        path = next((self.output / "history").glob("*.parquet"))
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"modified")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_als(self.spark, self.output)
        finally:
            path.write_bytes(original)
        marker = self.output / "INCOMPLETE"
        try:
            marker.touch()
            with self.assertRaisesRegex(ValueError, "completed ALS"):
                load_als(self.spark, self.output)
        finally:
            marker.unlink()

    def test_ranking_aggregate_matches_hand_calculated_macro_metrics(self):
        from recsys.spark_ranking import aggregate_ranking
        # User 3 has a relevant cold movie and receives no recommendations. That
        # zero-hit user must remain in both macro-average denominators.
        top = self.spark.sql("SELECT * FROM VALUES (1,10),(1,20),(2,40) AS t(userId,movieId)")
        positives = self.spark.sql("SELECT * FROM VALUES (1,10),(1,30),(2,40),(3,999) AS p(userId,movieId)")
        result = aggregate_ranking(top, positives, 2)
        self.assertEqual(result["evaluated_users"], 3)
        self.assertAlmostEqual(result["precision_at_k"], 1 / 3)
        self.assertAlmostEqual(result["recall_at_k"], 0.5)

    def test_full_catalog_ranking_includes_cold_users_and_cold_items(self):
        from recsys.experiment_config import RankingConfig
        from recsys.spark_model import evaluate_als
        result = evaluate_als(self.spark, self.data, self.output, ranking=RankingConfig(k=2))
        ranking = result["ranking"]
        self.assertEqual(ranking["protocol"]["eligible_users"], 3)
        self.assertEqual(ranking["protocol"]["selected_users"], 3)
        self.assertFalse(ranking["protocol"]["sampled"])
        self.assertEqual(ranking["protocol"]["candidate_pair_upper_bound"], 12)
        # User 1 can retrieve movie 3, user 2 cannot retrieve cold movie 5, and
        # cold user 99 receives movie 2 via popularity. K=2 makes order irrelevant.
        for mode in ("als", "popularity"):
            self.assertAlmostEqual(ranking[mode]["precision_at_k"], 1 / 3)
            self.assertAlmostEqual(ranking[mode]["recall_at_k"], 2 / 3)
        self.assertEqual(result["holdout_rows"], 4)  # Rating RMSE still uses all rows.

    def test_ranking_budget_fails_before_candidate_cross_join(self):
        from recsys.experiment_config import RankingConfig
        from recsys.spark_model import _ratings, load_als
        from recsys.spark_ranking import evaluate_ranking
        model, _ = load_als(self.spark, self.output)
        holdout, _ = _ratings(self.spark, self.data, "validation")
        history = self.spark.read.parquet(str(self.output / "history"))
        items = self.spark.read.parquet(str(self.output / "items"))
        with patch("recsys.spark_ranking.F.broadcast", side_effect=AssertionError("Must not build candidates")):
            with self.assertRaisesRegex(ValueError, "candidate pairs"):
                evaluate_ranking(model, holdout, history, items, RankingConfig(max_pairs=1))

    def test_ranking_sample_is_repeatable_and_reports_its_population(self):
        from recsys.experiment_config import RankingConfig
        from recsys.spark_model import _ratings, load_als
        from recsys.spark_ranking import evaluate_ranking
        model, _ = load_als(self.spark, self.output)
        holdout, _ = _ratings(self.spark, self.data, "validation")
        history = self.spark.read.parquet(str(self.output / "history"))
        items = self.spark.read.parquet(str(self.output / "items"))
        config = RankingConfig(k=2, user_limit=1, seed=17)
        first = evaluate_ranking(model, holdout, history, items, config)
        second = evaluate_ranking(model, holdout, history, items, config)
        self.assertEqual(first, second)
        self.assertTrue(first["protocol"]["sampled"])
        self.assertEqual(first["protocol"]["selected_users"], 1)
        self.assertEqual(first["protocol"]["eligible_users"], 3)

    def test_empty_relevance_population_has_null_ranking_metrics(self):
        from recsys.experiment_config import RankingConfig
        from recsys.spark_ranking import evaluate_ranking
        holdout = self.spark.sql("SELECT 1 AS userId, 1 AS movieId, 1.0 AS rating")
        history = self.spark.read.parquet(str(self.output / "history"))
        items = self.spark.read.parquet(str(self.output / "items"))
        result = evaluate_ranking(object(), holdout, history, items, RankingConfig())
        self.assertEqual(result["protocol"]["eligible_users"], 0)
        self.assertIsNone(result["als"]["precision_at_k"])
        self.assertEqual(result["als"]["evaluated_users"], 0)

    def test_als_experiment_selects_validation_without_reading_test_data(self):
        from recsys.experiment_config import RankingConfig
        from recsys.experiments import run_experiment
        copied = self.root / "sealed-test-experiment-data"
        shutil.copytree(self.data, copied)
        for path in (copied / "interactions" / "split=test").glob("*.parquet"):
            path.write_bytes(b"sealed test split is deliberately unreadable")
        output = self.root / "als-experiment"
        result = run_experiment(copied, output, engine="als", ranks=[1, 2],
                                regularizations=[0.1], iterations=1, blocks=2,
                                ranking=RankingConfig(k=2), spark=self.spark)
        self.assertEqual(result["trial_count"], 2)
        self.assertFalse(result["test_evaluated"])
        self.assertEqual(result["selection_split"], "validation")
        expected = min(result["trials"], key=lambda trial: (trial["metrics"]["rmse"], trial["trial_id"]))
        self.assertEqual(result["best_trial"], expected["trial_id"])
        self.assertTrue((output / result["best_model"] / "model.json").exists())
