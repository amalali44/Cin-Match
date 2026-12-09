import unittest

from recsys.experiment_config import RankingConfig, select_trial, trial_grid


class ExperimentConfigTests(unittest.TestCase):
    def test_sorted_bounded_grid_and_duplicates(self):
        grid = trial_grid("als", [4, 2], [0.1, 0.05], iterations=2, blocks=2)
        self.assertEqual([(p["rank"], p["regularization"]) for p in grid],
                         [(2, 0.05), (2, 0.1), (4, 0.05), (4, 0.1)])
        for ranks, regularizations in (([1, 1], None), ([], None), ([1], [0.1, 0.1]),
                                       (list(range(1, 14)), [0.1])):
            with self.subTest(ranks=ranks), self.assertRaises(ValueError):
                trial_grid("als", ranks, regularizations)

    def test_rejects_invalid_hyperparameters(self):
        for options in ({"engine": "svd", "ranks": [129]}, {"engine": "als", "ranks": [0]},
                        {"engine": "als", "ranks": [2], "regularizations": [float("nan")]},
                        {"engine": "als", "ranks": [2], "iterations": 0},
                        {"engine": "svd", "ranks": [2], "regularizations": [0.1]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                trial_grid(**options)

    def test_selects_objective_direction_and_stable_ties(self):
        trials = [{"trial_id": "trial-002", "metrics": {"rmse": 1.0, "recall_at_k": 0.2}},
                  {"trial_id": "trial-001", "metrics": {"rmse": 1.0, "recall_at_k": 0.4}}]
        self.assertEqual(select_trial(trials, "rmse")["trial_id"], "trial-001")
        self.assertEqual(select_trial(trials, "recall_at_k")["trial_id"], "trial-001")
        with self.assertRaisesRegex(ValueError, "finite validation"):
            select_trial([{"trial_id": "trial-001", "metrics": {"recall_at_k": None}}], "recall_at_k")

    def test_invalid_ranking_budgets_and_thresholds(self):
        RankingConfig().validate()
        for options in ({"k": 0}, {"k": 101}, {"threshold": float("nan")}, {"threshold": 5.1},
                        {"user_limit": 0}, {"max_pairs": 0}, {"seed": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                RankingConfig(**options).validate()
