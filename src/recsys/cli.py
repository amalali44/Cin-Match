"""CinMatch: personalized movie recommendation and analytics pipeline."""

import argparse
import csv
import json
import sys
from importlib.resources import files
from pathlib import Path

from recsys.data import profile_ratings


def _run_experiment(args) -> int:
    """Validate trial budgets before imports; share one Spark session for ALS."""
    from recsys.experiment_config import RankingConfig, trial_grid
    from recsys.experiments import run_experiment

    ranking = RankingConfig(args.k, args.threshold, args.ranking_users, args.max_pairs, args.seed)
    ranking.validate()
    trial_grid(args.engine, args.ranks, args.regularizations, args.iterations, args.blocks, args.seed)
    options = dict(engine=args.engine, ranks=args.ranks, regularizations=args.regularizations,
                   iterations=args.iterations, blocks=args.blocks, seed=args.seed,
                   objective=args.objective, ranking=ranking)
    if args.engine == "svd":
        try:
            report = run_experiment(args.data, args.output, **options)
        except ImportError as exc:
            raise RuntimeError('SVD experiments require: python -m pip install ".[ml]"') from exc
    else:
        try:
            from pyspark.errors import PySparkException
            from py4j.protocol import Py4JJavaError
            from pyspark.sql import SparkSession
        except ImportError as exc:
            raise RuntimeError('ALS experiments require: python -m pip install ".[spark]" and Java 17+') from exc
        spark = None
        try:
            builder = SparkSession.builder.appName("CinMatchExperiment")
            if args.master:
                builder = builder.master(args.master)
            spark = builder.getOrCreate()
            report = run_experiment(args.data, args.output, spark=spark, **options)
        except (PySparkException, Py4JJavaError) as exc:
            raise RuntimeError(f"Spark experiment failed: {exc}") from exc
        except ImportError as exc:
            raise RuntimeError('ALS experiments require: python -m pip install ".[spark]"') from exc
        finally:
            if spark is not None:
                spark.stop()
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def _run_als(args) -> int:
    """Dispatch ALS commands with optional imports and one Spark session per run."""
    from recsys.als_config import ALSConfig

    config = None
    # Validate cheap settings before starting Java. This keeps CLI mistakes
    # actionable even on a machine without the optional Spark runtime installed.
    if args.command == "als-train":
        config = ALSConfig(args.rank, args.iterations, args.regularization, args.seed, args.blocks)
        config.validate()
    ranking = None
    if args.command == "als-evaluate" and not args.skip_ranking:
        from recsys.experiment_config import RankingConfig
        ranking = RankingConfig(args.k, args.threshold, args.ranking_users, args.max_pairs, args.seed)
        ranking.validate()
    if args.command == "als-evaluate" and args.output:
        # Protect both model artifacts and ETL source files from report writes;
        # changing either would invalidate the saved provenance/checksums.
        if args.output.exists():
            raise ValueError("Evaluation output already exists; choose a new JSON file")
        if any(args.output.resolve().is_relative_to(root.resolve()) for root in (args.data, args.model)):
            raise ValueError("Evaluation output must be outside input and model directories")
    try:
        # Lazy imports keep profile, local SVD, and their help commands usable
        # without installing the distributed-model dependencies.
        from pyspark.errors import PySparkException
        from py4j.protocol import Py4JJavaError
        from pyspark.sql import SparkSession
        from recsys.spark_model import evaluate_als, recommend_als, train_als
    except ImportError as exc:
        raise RuntimeError('ALS commands require: python -m pip install ".[spark]" and Java 17+') from exc
    spark = None
    try:
        builder = SparkSession.builder.appName("CinMatchALS")
        if args.master:
            builder = builder.master(args.master)
        spark = builder.getOrCreate()
        if args.command == "als-train":
            report = train_als(spark, args.data, args.output, config)
        elif args.command == "als-recommend":
            report = recommend_als(spark, args.model, args.user_id, args.k)
        else:
            report = evaluate_als(spark, args.data, args.model, args.split, ranking=ranking)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x", encoding="utf-8") as stream:
                    stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (PySparkException, Py4JJavaError) as exc:
        raise RuntimeError(f"Spark ALS failed: {exc}") from exc
    finally:
        # Release the JVM's Spark context on success and on model/data failures.
        if spark is not None:
            spark.stop()


def _run_ml(args) -> int:
    try:
        from recsys.model import RecommendationModel, evaluate, train
    except ImportError as exc:
        raise RuntimeError('Model commands require: python -m pip install ".[ml]"') from exc
    if args.command == "train":
        report = train(args.data, args.output, args.rank, args.seed)
    elif args.command == "recommend":
        model, _ = RecommendationModel.load(args.model)
        report = model.recommend(args.user_id, args.k)
    elif args.command == "evaluate":
        if args.output:
            if args.output.exists():
                raise ValueError("Evaluation output already exists; choose a new JSON file")
            if any(args.output.resolve().is_relative_to(root.resolve()) for root in (args.data, args.model)):
                raise ValueError("Evaluation output must be outside input and model directories")
        report = evaluate(args.data, args.model, args.split, args.k, args.threshold)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        from recsys.demo import run_demo
        report = run_demo(args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def _run_etl(args) -> int:
    from recsys.etl_config import ETLConfig

    config = ETLConfig(args.ratings, args.movies, args.output,
                       args.train_end, args.validation_end, args.buckets)
    config.validate()
    try:
        from pyspark.errors import PySparkException
        from py4j.protocol import Py4JJavaError
        from pyspark.sql import SparkSession
        from recsys.etl import run_etl
    except ImportError as exc:
        raise RuntimeError('ETL requires the Spark extra: python -m pip install ".[spark]"') from exc
    spark = None
    try:
        builder = SparkSession.builder.appName("CinMatchETL")
        if args.master:
            builder = builder.master(args.master)
        spark = builder.getOrCreate()
        report = run_etl(spark, config)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (PySparkException, Py4JJavaError) as exc:
        raise RuntimeError(f"Spark ETL failed: {exc}") from exc
    finally:
        if spark is not None:
            spark.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="recsys", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile", help="Validate and summarize ratings CSV")
    source = profile.add_mutually_exclusive_group(required=True)
    source.add_argument("--ratings", type=Path, help="Path to MovieLens ratings.csv")
    source.add_argument("--sample", action="store_true", help="Use synthetic bundled data")
    profile.add_argument("--output", type=Path, help="Also save the JSON report")
    etl = commands.add_parser("etl", help="Build split Parquet features with PySpark and SQL")
    etl.add_argument("--ratings", type=Path, required=True)
    etl.add_argument("--movies", type=Path, required=True)
    etl.add_argument("--output", type=Path, required=True, help="New run directory; never overwritten")
    etl.add_argument("--train-end", type=int, required=True, help="Inclusive Unix timestamp")
    etl.add_argument("--validation-end", type=int, required=True, help="Inclusive Unix timestamp")
    etl.add_argument("--buckets", type=int, default=16, help="User hash partitions per split (1-1024)")
    etl.add_argument("--master", help="Spark master, e.g. local[2]; otherwise use Spark configuration")
    train = commands.add_parser("train", help="Train a bounded scikit-learn SVD baseline from ETL Parquet")
    train.add_argument("--data", type=Path, required=True, help="Completed ETL run directory")
    train.add_argument("--output", type=Path, required=True, help="New model directory")
    train.add_argument("--rank", type=int, default=20)
    train.add_argument("--seed", type=int, default=42)
    recommend = commands.add_parser("recommend", help="Recommend unseen movies using a saved model")
    recommend.add_argument("--model", type=Path, required=True)
    recommend.add_argument("--user-id", type=int, required=True)
    recommend.add_argument("--k", type=int, default=10)
    evaluate = commands.add_parser("evaluate", help="Compare SVD and popularity on a held-out split")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluate.add_argument("--k", type=int, default=10)
    evaluate.add_argument("--threshold", type=float, default=4.0)
    evaluate.add_argument("--output", type=Path, help="Optional new JSON report file")
    demo = commands.add_parser("demo", help="Run a synthetic training/inference/evaluation demo without Java")
    demo.add_argument("--output", type=Path, required=True, help="New demo directory")
    als_train = commands.add_parser("als-train", help="Train distributed Spark ALS from ETL Parquet")
    als_train.add_argument("--data", type=Path, required=True)
    als_train.add_argument("--output", type=Path, required=True)
    als_train.add_argument("--rank", type=int, default=20)
    als_train.add_argument("--iterations", type=int, default=10)
    als_train.add_argument("--regularization", type=float, default=0.1)
    als_train.add_argument("--seed", type=int, default=42)
    als_train.add_argument("--blocks", type=int, default=4)
    als_train.add_argument("--master", help="Spark master, e.g. local[2]")
    als_recommend = commands.add_parser("als-recommend", help="Recommend unseen movies from a saved ALS model")
    als_recommend.add_argument("--model", type=Path, required=True)
    als_recommend.add_argument("--user-id", type=int, required=True)
    als_recommend.add_argument("--k", type=int, default=10)
    als_recommend.add_argument("--master")
    als_evaluate = commands.add_parser("als-evaluate", help="Evaluate ALS rating error, coverage, and bounded ranking metrics")
    als_evaluate.add_argument("--data", type=Path, required=True)
    als_evaluate.add_argument("--model", type=Path, required=True)
    als_evaluate.add_argument("--split", choices=["validation", "test"], default="validation")
    als_evaluate.add_argument("--output", type=Path, help="Optional new JSON report")
    als_evaluate.add_argument("--master")
    als_evaluate.add_argument("--k", type=int, default=10)
    als_evaluate.add_argument("--threshold", type=float, default=4.0)
    als_evaluate.add_argument("--ranking-users", type=int, default=100, help="Maximum relevant users in deterministic ranking sample")
    als_evaluate.add_argument("--max-pairs", type=int, default=10_000_000, help="Pre-scoring candidate-pair budget")
    als_evaluate.add_argument("--seed", type=int, default=42)
    als_evaluate.add_argument("--skip-ranking", action="store_true", help="Compute all-row rating metrics only")
    experiment = commands.add_parser("experiment", help="Select a saved model using validation-only parameter trials")
    experiment.add_argument("--data", type=Path, required=True)
    experiment.add_argument("--output", type=Path, required=True, help="New experiment directory")
    experiment.add_argument("--engine", choices=["svd", "als"], default="svd")
    experiment.add_argument("--ranks", type=int, nargs="+", default=[10, 20])
    experiment.add_argument("--regularizations", type=float, nargs="+", help="ALS regularization grid only")
    experiment.add_argument("--iterations", type=int, default=10, help="ALS iterations per trial")
    experiment.add_argument("--blocks", type=int, default=4, help="ALS factor blocks")
    experiment.add_argument("--seed", type=int, default=42)
    experiment.add_argument("--objective", choices=["rmse", "precision_at_k", "recall_at_k"], default="rmse")
    experiment.add_argument("--k", type=int, default=10)
    experiment.add_argument("--threshold", type=float, default=4.0)
    experiment.add_argument("--ranking-users", type=int, default=100, help="ALS relevant-user ranking sample limit")
    experiment.add_argument("--max-pairs", type=int, default=10_000_000, help="ALS ranking candidate-pair budget")
    experiment.add_argument("--master", help="Spark master for ALS experiments")
    args = parser.parse_args(argv)
    try:
        if args.command == "experiment":
            return _run_experiment(args)
        if args.command.startswith("als-"):
            return _run_als(args)
        if args.command == "etl":
            return _run_etl(args)
        if args.command in ("train", "recommend", "evaluate", "demo"):
            return _run_ml(args)
        if args.sample:
            resource = files("recsys").joinpath("fixtures/ratings.csv")
            with resource.open("r", encoding="utf-8", newline="") as stream:
                report = profile_ratings(stream)
            report["source"] = "bundled-synthetic-sample"
        else:
            if args.output and args.output.resolve() == args.ratings.resolve():
                raise ValueError("Output must not overwrite the ratings input")
            with args.ratings.open("r", encoding="utf-8-sig", newline="") as stream:
                report = profile_ratings(stream)
            report["source"] = str(args.ratings)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
        print(payload, end="")
        return 0
    except (OSError, UnicodeError, ValueError, csv.Error, RuntimeError) as exc:
        print(f"recsys: {exc}", file=sys.stderr)
        return 2
