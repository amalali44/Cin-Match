"""Distributed explicit-rating ALS training, inference, and RMSE evaluation."""

import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

from pyspark import StorageLevel
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import functions as F, types as T

from recsys import __version__
from recsys.als_config import ALSConfig, artifact_signature, read_run, source_signature


def _ratings(spark, root, split):
    """Validate and select one partition while keeping every interaction in Spark.

    Recheck ETL output at the model boundary: a completed manifest does not
    guarantee that someone has not subsequently edited its Parquet files.
    """
    manifest = read_run(root)
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown split")
    base = (root / "interactions").resolve()
    partition = base / f"split={split}"
    if not partition.exists():
        if manifest["counts"]["splits"][split]:
            raise ValueError(f"Missing {split} partition declared by manifest")
        return spark.sql("SELECT CAST(NULL AS INT) AS userId, CAST(NULL AS INT) AS movieId, CAST(NULL AS DOUBLE) AS rating WHERE false"), 0
    # Even schema inference is restricted to this split. A sealed test partition
    # must remain unread during training and validation-only model selection.
    frame = spark.read.option("basePath", str(base)).parquet(str(partition))
    if not {"userId", "movieId", "rating", "split"}.issubset(frame.columns):
        raise ValueError("Interaction Parquet must contain userId, movieId, rating, and split")
    for name in ("userId", "movieId"):
        # Spark ALS uses signed 32-bit IDs. Reject floating-point identifiers
        # rather than truncating them during a cast and merging distinct users.
        if not isinstance(frame.schema[name].dataType, (T.IntegerType, T.LongType, T.ShortType, T.ByteType)):
            raise ValueError(f"{name} must have an integer Parquet type")
    if not isinstance(frame.schema["rating"].dataType, T.NumericType):
        raise ValueError("rating must have a numeric Parquet type")
    # Filtering the Hive split column lets Spark prune unrelated directories.
    # Features and labels from validation/test never reach estimator.fit().
    frame = frame.filter(F.col("split") == split).select("userId", "movieId", "rating")
    valid = (F.col("userId").between(1, 2**31 - 1) & F.col("movieId").between(1, 2**31 - 1)
             & F.col("rating").between(0.5, 5) & ~F.isnan("rating")
             & (F.col("rating") * 2 == F.floor(F.col("rating") * 2)))
    # A SQL comparison involving null is unknown, not false. Coalesce ensures
    # missing values are rejected instead of slipping through the filter.
    if frame.filter(~F.coalesce(valid, F.lit(False))).limit(1).count():
        raise ValueError("Invalid IDs or ratings in ETL output")
    actual = frame.count()
    if actual != manifest["counts"]["splits"][split]:
        raise ValueError(f"{split} count differs from ETL manifest")
    if frame.groupBy("userId", "movieId").count().filter("count > 1").limit(1).count():
        raise ValueError("Duplicate user/movie pairs in ETL output")
    return frame.select(F.col("userId").cast("int").alias("userId"),
                        F.col("movieId").cast("int").alias("movieId"),
                        F.col("rating").cast("double").alias("rating")), actual


def _catalog(spark, root):
    """Return unique movie IDs and titles, preventing join multiplication."""
    frame = spark.read.parquet(str((root / "movies").resolve()))
    if not {"movieId", "title"}.issubset(frame.columns):
        raise ValueError("Movie Parquet must contain movieId and title")
    if not isinstance(frame.schema["movieId"].dataType, (T.IntegerType, T.LongType)):
        raise ValueError("Catalog movieId must have an integer Parquet type")
    valid = F.col("movieId").between(1, 2**31 - 1) & (F.length(F.trim("title")) > 0)
    if frame.filter(~F.coalesce(valid, F.lit(False))).limit(1).count():
        raise ValueError("Invalid movie catalog")
    if frame.groupBy("movieId").count().filter("count > 1").limit(1).count():
        raise ValueError("Duplicate movie IDs in catalog")
    return frame.select(F.col("movieId").cast("int").alias("movieId"), "title")


def train_als(spark, data: Path, output: Path, config: ALSConfig) -> dict:
    """Fit explicit-rating ALS and publish an independent inference artifact.

    All training rows and latent factors stay distributed. Only aggregate counts,
    the training mean, and provenance metadata return to the Python driver.
    Failed runs retain INCOMPLETE and are never accepted by load_als().
    """
    config.validate()
    if output.exists():
        raise ValueError(f"Model output already exists: {output}")
    if output.resolve().is_relative_to(data.resolve()):
        raise ValueError("Model output must be outside the ETL directory")
    # Hash before any training action, then compare again before publication.
    # A model must not claim to represent an input that changed during fitting.
    source = source_signature(data)
    frame, count = _ratings(spark, data, "train")
    if not count:
        raise ValueError("Training split is empty")
    catalog = _catalog(spark, data)
    if frame.join(catalog, "movieId", "left_anti").limit(1).count():
        raise ValueError("Training movie is missing from the catalog")
    # ALS needs deterministic input, especially when Spark recomputes a lineage.
    # Fix partitioning/order and materialize it; MEMORY_AND_DISK permits spill.
    frame = (frame.repartition(config.blocks, "userId").sortWithinPartitions("userId", "movieId")
             .persist(StorageLevel.MEMORY_AND_DISK))
    model = None
    output.mkdir(parents=True, exist_ok=False)
    marker = output / "INCOMPLETE"
    marker.write_text("ALS model has not completed.\n", encoding="utf-8")
    try:
        frame.count()
        statistics = frame.agg(F.avg("rating").alias("mean"),
                               F.countDistinct("userId").alias("users"),
                               F.countDistinct("movieId").alias("movies")).first()
        # Explicit ALS learns the observed star ratings. Keep cold predictions as
        # NaN so evaluation can count them and apply a documented fallback.
        # Checkpointing is disabled here to avoid requiring an external checkpoint
        # directory. Large/long-running experiments may need that later support.
        estimator = ALS(userCol="userId", itemCol="movieId", ratingCol="rating", rank=config.rank,
                        maxIter=config.iterations, regParam=config.regularization, seed=config.seed,
                        numUserBlocks=config.blocks, numItemBlocks=config.blocks,
                        implicitPrefs=False, coldStartStrategy="nan", checkpointInterval=-1)
        model = estimator.fit(frame)
        model.write().save(str((output / "factors").resolve()))
        # Save history with the factors: inference can exclude previously rated
        # movies even when the original ETL directory is no longer available.
        frame.select("userId", "movieId").write.mode("errorifexists").parquet(str((output / "history").resolve()))
        # Fallback statistics use training ratings only. Catalog-only movies do
        # not become candidates because the inner join starts with rated items.
        items = frame.groupBy("movieId").agg(F.count("*").alias("rating_count"), F.avg("rating").alias("mean_rating"))
        items.join(catalog, "movieId").write.mode("errorifexists").parquet(str((output / "items").resolve()))
        if source_signature(data) != source:
            raise ValueError("Training inputs changed during fitting")
        report = {"schema_version": 1, "engine": "spark_als", "parameters": config.as_dict(),
                  "created_at": datetime.now(timezone.utc).isoformat(), "source": source,
                  "training": {"rows": count, "users": statistics.users, "movies": statistics.movies,
                               "global_mean": statistics.mean},
                  "versions": {"package": __version__, "python": platform.python_version(), "spark": spark.version},
                  "policies": {"ratings": "explicit", "checkpointing": "disabled",
                               "candidates": "training movies only", "fallback": "training item mean, otherwise global mean"},
                  "artifacts": artifact_signature(output)}
        temporary = output / "model.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Consumers require this completion record and the absence of INCOMPLETE.
        # Rename the JSON atomically after all Spark writers and hashes succeed.
        temporary.replace(output / "model.json")
        marker.unlink()
        return report
    finally:
        # ALS persists factor DataFrames internally. Release both those factors
        # and our cached ratings when this session is used for further work.
        frame.unpersist()
        if model is not None:
            model.userFactors.unpersist()
            model.itemFactors.unpersist()


def load_als(spark, directory: Path):
    """Verify the complete saved artifact set before Spark deserializes factors."""
    if (directory / "INCOMPLETE").exists() or not (directory / "model.json").is_file():
        raise ValueError("Require a completed ALS model directory")
    report = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("schema_version") != 1 or report.get("engine") != "spark_als":
        raise ValueError("Unsupported ALS model format")
    if artifact_signature(directory) != report.get("artifacts"):
        raise ValueError("ALS artifact checksum mismatch")
    model = ALSModel.load(str((directory / "factors").resolve()))
    return model, report


def recommend_als(spark, directory: Path, user_id: int, k=10) -> dict:
    """Score unseen training movies for one user and collect at most K results.

    Exact one-user candidate scoring avoids oversampling K+history guesses that
    can produce short lists after filtering previously rated movies.
    """
    if type(user_id) is not int or not 0 < user_id <= 2**31 - 1:
        raise ValueError("user-id must be a positive signed 32-bit integer")
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k must be between 1 and 100")
    model, report = load_als(spark, directory)
    items = spark.read.parquet(str((directory / "items").resolve()))
    history = spark.read.parquet(str((directory / "history").resolve())).filter(F.col("userId") == user_id)
    # A left anti join removes history before scoring. No rating histories or
    # full candidate lists are collected into driver-side Python objects.
    candidates = items.join(history.select("movieId"), "movieId", "left_anti")
    known = bool(model.userFactors.filter(F.col("id") == user_id).limit(1).count())
    if known:
        candidates = candidates.withColumn("userId", F.lit(user_id).cast("int"))
        ranked = (model.transform(candidates).withColumnRenamed("prediction", "score")
                  .filter(F.col("score").isNotNull() & ~F.isnan("score"))
                  .orderBy(F.desc("score"), "movieId"))
    else:
        # An unknown user has no latent factor. Popularity provides a stable
        # ordering: count first, then training mean, then movie ID for exact ties.
        ranked = (candidates.withColumn("score", F.col("mean_rating"))
                  .orderBy(F.desc("rating_count"), F.desc("mean_rating"), "movieId"))
    rows = ranked.select("movieId", "title", "score").limit(k).collect()
    return {"user_id": user_id, "requested_k": k, "strategy": "als" if known else "popularity_fallback",
            "training_rows": report["training"]["rows"],
            "recommendations": [{"movie_id": row.movieId, "title": row.title, "score": row.score} for row in rows]}


def evaluate_als(spark, data: Path, directory: Path, split="validation", ranking=None) -> dict:
    """Compute all-row rating error and optional bounded ranking metrics.

    RankingConfig controls a deterministic sample of relevant users and a full
    catalog candidate budget. Sampling never changes the all-row RMSE or warm
    prediction coverage, so the report identifies the two populations separately.
    """
    if ranking is not None:
        ranking.validate()
    if split not in ("validation", "test"):
        raise ValueError("Evaluation split must be validation or test")
    model, report = load_als(spark, directory)
    if source_signature(data) != report["source"]:
        raise ValueError("Training source differs from this ALS model's source")
    before = source_signature(data, split)
    holdout, count = _ratings(spark, data, split)
    if not count:
        raise ValueError(f"{split} split is empty")
    history = spark.read.parquet(str((directory / "history").resolve()))
    # Repeated train/holdout pairs would make the measured task easier through
    # leakage. The ETL deduplication policy should already make them disjoint.
    if holdout.join(history, ["userId", "movieId"], "inner").limit(1).count():
        raise ValueError("Holdout overlaps training user/movie pairs")
    items = spark.read.parquet(str((directory / "items").resolve()))
    # Retain every row, including new users and new movies. Dropping NaN outputs
    # would inflate apparent coverage and conceal cold-start errors.
    predictions = model.transform(holdout).join(items.select("movieId", "mean_rating"), "movieId", "left")
    warm = F.col("prediction").isNotNull() & ~F.isnan("prediction") & (F.abs(F.col("prediction")) < F.lit(float("inf")))
    # Known movies use their training mean; unseen movies use the training global
    # mean. Predictions are clipped to the dataset's star-rating range for RMSE.
    fallback = F.coalesce(F.col("mean_rating"), F.lit(report["training"]["global_mean"]))
    als_score = F.greatest(F.lit(0.5), F.least(F.lit(5.0), F.when(warm, F.col("prediction")).otherwise(fallback)))
    popularity_score = F.greatest(F.lit(0.5), F.least(F.lit(5.0), fallback))
    # One distributed aggregate returns a handful of scalars. Warm RMSE is null
    # when no row has both a learned user factor and a learned movie factor.
    summary = predictions.agg(F.sum(F.when(warm, 1).otherwise(0)).alias("warm_rows"),
                              F.avg(F.pow(als_score - F.col("rating"), 2)).alias("mse"),
                              F.avg(F.when(warm, F.pow(als_score - F.col("rating"), 2))).alias("warm_mse"),
                              F.avg(F.pow(popularity_score - F.col("rating"), 2)).alias("popularity_mse")).first()
    ranking_report = None
    if ranking is not None:
        from recsys.spark_ranking import evaluate_ranking
        ranking_report = evaluate_ranking(model, holdout, history, items, ranking)
    # Ranking may launch additional Spark jobs. Recheck provenance after all of
    # them, so an edited input cannot produce a falsely comparable final report.
    if source_signature(data, split) != before or source_signature(data) != report["source"]:
        raise ValueError("Evaluation inputs changed during scoring")
    return {"schema_version": 1, "engine": "spark_als", "split": split, "holdout_rows": count,
            "warm_rows": summary.warm_rows, "cold_rows": count - summary.warm_rows,
            "warm_prediction_coverage": summary.warm_rows / count,
            "metrics": {"als_rmse_with_fallback": math.sqrt(summary.mse),
                        "als_warm_rmse": math.sqrt(summary.warm_mse) if summary.warm_mse is not None else None,
                        "popularity_rmse_with_fallback": math.sqrt(summary.popularity_mse)},
            "source": before, "model_artifacts": report["artifacts"], "ranking": ranking_report,
            "protocol": {"predictions": "clipped to 0.5-5.0; cold rows retained with fallback",
                         "ranking_metrics": "bounded relevant-user sample; see ranking.protocol" if ranking is not None else "disabled"}}
