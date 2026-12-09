"""Distributed, bounded full-catalog ranking evaluation for Spark ALS."""

from pyspark import StorageLevel
from pyspark.sql import Window, functions as F

from recsys.experiment_config import RankingConfig


def aggregate_ranking(top, positives, k):
    """Macro-average fixed-K precision and all-positive recall inside Spark.

    positives retains movies absent from training. Users with no returned items
    are retained by the left join and receive zero hits, rather than vanishing.
    Inputs have unique user/movie pairs as enforced by the ETL/model boundary.
    """
    counts = positives.groupBy("userId").agg(F.count("*").alias("relevant_count"))
    hits = top.join(positives, ["userId", "movieId"], "inner").groupBy("userId").agg(F.count("*").alias("hits"))
    result = (counts.join(hits, "userId", "left").fillna({"hits": 0})
              .agg(F.count("*").alias("users"), F.avg(F.col("hits") / F.lit(k)).alias("precision"),
                   F.avg(F.col("hits") / F.col("relevant_count")).alias("recall")).first())
    return {"precision_at_k": result.precision, "recall_at_k": result.recall,
            "evaluated_users": result.users}


def evaluate_ranking(model, holdout, history, items, config: RankingConfig):
    """Score a reproducible user sample; collect summary scalars only.

    The candidate-pair budget is checked before any cross join is constructed.
    Rating RMSE remains an all-row metric in evaluate_als; sampling applies only
    to these more expensive full-catalog ranking metrics.
    """
    config.validate()
    # Titles are useful for inference but unnecessary for ranking metrics. Keep
    # them out of the cached candidate matrix to reduce per-pair storage costs.
    items = items.select("movieId", "rating_count", "mean_rating")
    positives = holdout.filter(F.col("rating") >= config.threshold).select("userId", "movieId")
    eligible = positives.select("userId").distinct()
    population = eligible.count()
    users = (eligible.orderBy(F.xxhash64("userId", F.lit(config.seed)), "userId")
             .limit(config.user_limit).persist(StorageLevel.MEMORY_AND_DISK))
    scores = None
    try:
        selected = users.count()
        item_count = items.count()
        pair_bound = selected * item_count
        if pair_bound > config.max_pairs:
            raise ValueError(f"Ranking needs up to {pair_bound:,} candidate pairs, exceeding max_pairs={config.max_pairs:,}; lower ranking-users or explicitly raise the budget")
        protocol = {"k": config.k, "relevance_threshold": config.threshold,
                    "eligible_users": population, "selected_users": selected,
                    "sampled": selected < population, "seed": config.seed,
                    "user_limit": config.user_limit, "training_movies": item_count,
                    "candidate_pair_upper_bound": pair_bound, "max_pairs": config.max_pairs,
                    "sampling": "ascending xxhash64(userId, seed), tie-break by userId",
                    "candidates": "all training movies, excluding training history",
                    "precision_denominator": "fixed K, including short/empty lists",
                    "recall_denominator": "all relevant holdout movies, including cold items"}
        if selected == 0:
            empty = {"precision_at_k": None, "recall_at_k": None, "evaluated_users": 0}
            return {"protocol": protocol, "als": empty, "popularity": dict(empty)}

        selected_positives = positives.join(users, "userId", "inner")
        known = model.userFactors.select(F.col("id").alias("userId"), F.lit(True).alias("known_user"))
        # Only the small selected-user frame is broadcast. The catalog and the
        # candidate scores remain distributed, even for a large MovieLens run.
        candidates = (F.broadcast(users).crossJoin(items)
                      .join(history, ["userId", "movieId"], "left_anti")
                      .join(known, "userId", "left").fillna({"known_user": False}))
        scores = model.transform(candidates).persist(StorageLevel.MEMORY_AND_DISK)
        finite = F.col("prediction").isNotNull() & ~F.isnan("prediction") & (F.abs(F.col("prediction")) < F.lit(float("inf")))
        usable = scores.filter(~F.col("known_user") | finite)
        # Known users sort by ALS score. New users sort by training popularity,
        # matching als-recommend rather than treating NaN as a good prediction.
        als_order = Window.partitionBy("userId").orderBy(
            F.when(F.col("known_user"), F.col("prediction")).otherwise(F.lit(0.0)).desc(),
            F.when(~F.col("known_user"), F.col("rating_count")).otherwise(F.lit(0)).desc(),
            F.when(~F.col("known_user"), F.col("mean_rating")).otherwise(F.lit(0.0)).desc(), "movieId")
        popularity_order = Window.partitionBy("userId").orderBy(F.desc("rating_count"), F.desc("mean_rating"), "movieId")
        als_top = usable.withColumn("position", F.row_number().over(als_order)).filter(F.col("position") <= config.k)
        popular_top = scores.withColumn("position", F.row_number().over(popularity_order)).filter(F.col("position") <= config.k)
        return {"protocol": protocol,
                "als": aggregate_ranking(als_top.select("userId", "movieId"), selected_positives, config.k),
                "popularity": aggregate_ranking(popular_top.select("userId", "movieId"), selected_positives, config.k)}
    finally:
        if scores is not None:
            scores.unpersist()
        users.unpersist()
