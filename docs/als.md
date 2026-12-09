# Distributed ALS recommendations

CinMatch now supports Spark's explicit-rating alternating least squares (ALS)
model alongside the local scikit-learn SVD baseline. ALS learns separate user
and movie latent factors from observed training ratings. Unlike the mean-imputed
local baseline, it optimizes an explicit observed-rating objective.

## Prerequisites and first run

Use Python 3.11+, Java 17+, and a completed ETL directory. Install:

```sh
python -m pip install -e ".[spark]"
```

This extra includes PySpark 4.0.1 and NumPy. It does not require scikit-learn or
PyArrow. Existing Windows development setups still need the Java filesystem
adapter described in `docs/etl.md`; the Linux CI runtime uses standard Hadoop.

```sh
recsys als-train --data artifacts/sample-etl --output artifacts/als-model --rank 2 --iterations 3 --regularization 0.1 --seed 42 --blocks 2 --master "local[2]"
recsys als-recommend --model artifacts/als-model --user-id 1 --k 3 --master "local[2]"
recsys als-evaluate --data artifacts/sample-etl --model artifacts/als-model --split validation --k 3 --ranking-users 100 --output artifacts/als-validation.json --master "local[2]"
```

Use a new model directory/report filename for each run. For the bundled ETL
sample, user 1 has two unseen training movies to recommend. Example outputs
are synthetic correctness checks, not measured real-world recommendation quality.

## Training and scale

Training reads only the Hive `split=train` partition under `interactions/` and
the movie catalog. It checks the declared count, IDs, ratings, duplicate pairs,
and metadata joins at the model boundary. No rating matrix is collected into
Python, and there is no inherited 200,000-row limit from the local SVD path.
Counts, means, and file checksums are the driver-side metadata.

The frame is partitioned and sorted by training identifiers, materialized with
`MEMORY_AND_DISK`, and passed to Spark ALS. The parameters are:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--rank` | 20 | Number of latent factors, range 1–256 |
| `--iterations` | 10 | Optimization iterations, range 1–100 |
| `--regularization` | 0.1 | Positive, finite regularization strength |
| `--seed` | 42 | Nonnegative signed 32-bit random seed |
| `--blocks` | 4 | User and item factor block counts, range 1–1024 |

Factor blocks differ from ETL user buckets. Adjust Spark driver/executor memory,
shuffle settings, and blocks for the available hardware. Fixed seeds and a
materialized input support repeatability; different hardware, Spark versions,
or partition settings can change floating-point results.

Automatic ALS checkpointing is disabled to avoid requiring an external
checkpoint directory in the current CLI. Long-running production jobs may
need checkpoint/recovery support. This milestone adds a distributed training
implementation; it does not demonstrate a full MovieLens 25M execution.

Input/output paths remain local or shared-filesystem paths mounted identically
on driver and executors. Object-store URI handling is not implemented. Omit
`--master` to use the deployment's configured Spark master.

## Saved model and inference

The model output contains:

- `factors/`: Spark's native ALS model metadata and factor Parquet files.
- `history/`: training user/movie pairs for seen-item exclusion.
- `items/`: training movie counts, means, and titles for inference/fallbacks.
- `model.json`: parameters, training counts/global mean, runtime versions,
  training-source signatures, and checksums of saved model files.

Failed publication leaves `INCOMPLETE`. Loading requires the completed model
record, no incomplete marker, and matching artifact checksums. Existing output
directories are never overwritten. Saved factors/history/statistics let
inference run without the original ETL directory.

For a known user, inference removes rated movies with a distributed anti join,
scores every remaining training movie through ALS, sorts by score/movie ID, and
collects at most K rows. It does not construct all-user candidate arrays or
guess how much oversampling is needed to exclude seen movies.

Unknown users get popularity sorted by training count, training mean, and movie
ID. Returned scores are raw ALS scores for known users and movie means for the
popularity fallback. They are not probabilities. K is limited to 1–100;
catalog-only movies are not candidates because they lack learned item factors.

## Evaluation and honest coverage

Validation is the default; `--split test` explicitly selects the final holdout.
The supplied ETL training signature must match the one recorded in the model.
Train/holdout user/movie overlap is rejected, and holdout hashes are recorded
and rechecked around scoring.

ALS retains NaN predictions for new users/items rather than dropping those
rows. Rating evaluation uses a known movie's training mean as fallback, or the
training global mean when the movie is unknown. All predictions are clipped to
the MovieLens 0.5–5 rating range for error calculation.

The report includes holdout, warm, and cold counts; warm prediction coverage;
all-row ALS RMSE with fallback; warm-only ALS RMSE; and all-row popularity RMSE
with the same fallback policy. A cold-only holdout has zero coverage and null
warm RMSE. An empty holdout fails with an explicit error.

`als-evaluate` also computes distributed Precision@K and Recall@K on an explicitly
reported deterministic relevant-user sample. Default sample limit is 100 users;
the full-catalog candidate budget defaults to ten million pairs and is checked
before scoring. All-row rating metrics retain their original population.
Use `--skip-ranking` to compute rating metrics only. See [experiment protocols](experiments.md)
for denominators, cold-user ordering, budgets, and validation-only parameter
selection through the `experiment --engine als` command. Docker and real-data
benchmarks remain separate milestones.

## Tests and code comments

The new modules document input validation, deterministic training, provenance,
publication, seen-item filtering, and cold-start accounting next to the code.
Run Spark integration tests with `RECSYS_RUN_SPARK_TESTS=1` and Java configured:

```sh
python -m unittest discover -s tests -v
```

The ALS fixture includes warm, new-user, new-movie, and fully cold interactions.
Tests train and reload a real model, verify unseen-item recommendations and
fallback order, hand-check RMSE including all cold rows, and reject source/model
tampering. CI exercises both local SVD and ALS against Spark-generated ETL data.

Algorithm reference: [Spark 4.0.1 collaborative filtering documentation](https://spark.apache.org/docs/4.0.1/ml-collaborative-filtering.html).
