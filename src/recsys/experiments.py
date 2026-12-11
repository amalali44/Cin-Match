"""Validation-only model selection with per-trial artifacts and audit reports."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from recsys import __version__
from recsys.als_config import ALSConfig, read_run, source_signature
from recsys.experiment_config import RankingConfig, select_trial, trial_grid


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_experiment(data: Path, output: Path, engine="svd", ranks=(10, 20),
                   regularizations=None, iterations=10, blocks=4, seed=42,
                   objective="rmse", ranking=None, spark=None):
    """Fit each model on training and select solely on the existing validation.

    Test ratings are never opened, evaluated, or used to break ties. Models are
    retained under stable trial directories; the summary points to the winner
    without copying potentially large distributed factor/history datasets.
    """
    ranking = ranking or RankingConfig(seed=seed)
    ranking.validate()
    grid = trial_grid(engine, ranks, regularizations, iterations, blocks, seed)
    if objective not in ("rmse", "precision_at_k", "recall_at_k"):
        raise ValueError("Unknown experiment objective")
    if output.exists() or output.resolve().is_relative_to(data.resolve()):
        raise ValueError("Experiment output must be new and outside the ETL input directory")
    manifest = read_run(data)
    if not manifest["counts"]["splits"]["validation"]:
        raise ValueError("Experiments require a nonempty validation split")
    if engine == "als" and spark is None:
        raise ValueError("ALS experiments require a Spark session")
    # Freeze only training/catalog and validation content. Metadata may declare a
    # test count, but this runner never hashes or reads test Parquet files.
    sources = {name: source_signature(data, name) for name in ("train", "validation")}
    output.mkdir(parents=True, exist_ok=False)
    marker = output / "INCOMPLETE"
    marker.write_text("Experiment has not completed.\n", encoding="utf-8")
    trials = []
    for number, parameters in enumerate(grid, 1):
        started = time.perf_counter()
        trial_id = f"trial-{number:03d}"
        directory = output / trial_id
        directory.mkdir()
        model_path = directory / "model"
        if engine == "svd":
            from recsys.model import evaluate, train
            model = train(data, model_path, **parameters)
            evaluation = evaluate(data, model_path, split="validation", k=ranking.k, threshold=ranking.threshold)
            scores = evaluation["metrics"]["svd"]
            metrics = {"rmse": scores["rmse_with_fallback"], "precision_at_k": scores["precision_at_k"],
                       "recall_at_k": scores["recall_at_k"], "warm_prediction_coverage": scores["warm_prediction_coverage"]}
            effective = model["parameters"]
        else:
            from recsys.spark_model import evaluate_als, train_als
            model = train_als(spark, data, model_path, ALSConfig(**parameters))
            evaluation = evaluate_als(spark, data, model_path, split="validation", ranking=ranking)
            metrics = {"rmse": evaluation["metrics"]["als_rmse_with_fallback"],
                       **{name: evaluation["ranking"]["als"][name] for name in ("precision_at_k", "recall_at_k")},
                       "warm_prediction_coverage": evaluation["warm_prediction_coverage"]}
            effective = model["parameters"]
        # Each trial is inspectable even if a later fit fails. INCOMPLETE stays
        # present until all trials, source checks, and selection have succeeded.
        _write_json(directory / "evaluation.json", evaluation)
        trial = {"trial_id": trial_id, "parameters": parameters, "effective_parameters": effective,
                 "metrics": metrics, "seconds": time.perf_counter() - started,
                 "model": f"{trial_id}/model", "evaluation": f"{trial_id}/evaluation.json"}
        trials.append(trial)
        _write_json(output / "trials.json", trials)
        if any(source_signature(data, name) != value for name, value in sources.items()):
            raise ValueError("Experiment inputs changed; trials are not comparable")
    best = select_trial(trials, objective)
    summary = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
               "package_version": __version__, "engine": engine, "objective": objective,
               "direction": "minimize" if objective == "rmse" else "maximize", "seed": seed,
               "selection_split": "validation", "test_evaluated": False,
               "trial_count": len(trials), "best_trial": best["trial_id"], "best_model": best["model"],
               "best_metrics": best["metrics"], "sources": sources,
               "ranking_settings": ranking.as_dict() if engine == "als" else
                   {"k": ranking.k, "threshold": ranking.threshold, "population": "all relevant local holdout users"},
               "trials": trials,
               "tie_break": "ascending stable trial ID from sorted parameter grid"}
    _write_json(output / "summary.json", summary)
    rows = ["# Validation experiment", "", f"Engine: {engine}. Selection objective: {objective}.",
            "Test data was not evaluated. Scores are validation results, not final test results.", "",
            "| Trial | Rank | Regularization | RMSE | Precision@K | Recall@K |", "|---|---:|---:|---:|---:|---:|"]
    for trial in trials:
        m = trial["metrics"]
        rows.append(f"| {trial['trial_id']} | {trial['parameters']['rank']} | {trial['parameters'].get('regularization', '—')} | {m['rmse']} | {m['precision_at_k']} | {m['recall_at_k']} |")
    rows.extend(["", f"Selected model: `{summary['best_model']}`.", ""])
    (output / "report.md").write_text("\n".join(rows), encoding="utf-8")
    marker.unlink()
    return summary
