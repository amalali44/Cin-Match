# Review notes: distributed ALS

Prepared December 4, 2026. Branch: `feature/distributed-als`, based on the merged
recommendation baseline in `origin/main`. Reviewed and approved for publication
in three separate commits.

Commit breakdown:

```text
Add ALS configuration and provenance checks
Add distributed ALS training and saved-model inference
Expose ALS commands and document the distributed workflow
```

## What changes

CinMatch's existing SVD model is a bounded local baseline. This milestone adds
Spark ALS as a distributed training path, keeping ratings and factors inside
Spark rather than collecting a full rating matrix into Python.

- `als-train`: fit an explicit-rating ALS model from the training partition of
  a completed ETL run. Expose rank, iterations, regularization, seed, and blocks.
- `als-recommend`: load the model and return unseen training movies with titles
  and scores. New users receive a training-popularity fallback.
- `als-evaluate`: evaluate validation/test rating predictions against a
  popularity baseline, retaining cold-start rows and reporting their coverage.
- Save factors, training history, item statistics, runtime versions, parameters,
  and input/artifact checksums in a standalone model directory.
- Add detailed comments and docstrings explaining the algorithms, validation,
  source checks, completion markers, seen-item exclusion, and evaluation policy.
- Add an explicit Windows PowerShell quick start for the Java-free local demo,
  using the virtual environment's Python directly without activation.

## Important review decisions

1. Only `split=train` is used to fit factors and compute fallback statistics.
   Train/holdout user/movie overlap is rejected during evaluation.
2. Known-user inference scores all eligible training movies for that one user,
   filters history with an anti join, and collects at most K results. It avoids
   building recommendation arrays for every user or guessing an oversampling size.
3. A cold prediction uses the item's training mean, or the training global mean
   when the item is unknown. All-row RMSE includes these rows; warm-only RMSE
   and warm/cold counts expose the difference. A fully cold holdout reports null
   warm RMSE and zero warm coverage.
4. Source hashes are checked around training/evaluation; model hashes are checked
   before loading. Existing outputs and incomplete models are refused.
5. The ALS path has no local SVD row cap. Actual resource requirements still
   depend on data size, rank, blocks, Spark settings, and hardware.
6. Automatic ALS checkpointing is disabled in this CLI. Large/long-running jobs
   may need checkpoint/recovery support in a subsequent milestone.
7. Distributed Precision@K/Recall@K, parameter tuning, Docker, and a full
   MovieLens 25M run remain future work. Local ranking metrics remain available
   through the existing SVD evaluation command.

## Verification

- All 57 tests passed locally, including seven new ALS integration tests, the
  existing ETL integration tests, and the SVD/model-metric suite.
- The integration runtime used Python 3.13, Spark 4.0.1, Java 17, and the existing
  Windows Java filesystem adapter.
- Tests train/save/reload a real ALS model, check seen-item filtering and fallback
  order, hand-calculate RMSE across warm/cold cases, and reject source/model
  tampering and train/holdout leakage.
- Installed `als-train`, `als-recommend`, and `als-evaluate` commands also passed
  against the actual saved Spark-generated synthetic ETL run. Review outputs are
  in `artifacts/als-review-20261204/` and `artifacts/als-validation-20261204.json`.
- That smoke evaluation retained all three validation interactions: one warm,
  two cold, and one-third warm prediction coverage. Its two-iteration synthetic
  model is untuned; these scores do not establish improvement over popularity.
- The updated CI job exercises ETL, SVD, and ALS CLI flows. Remote CI will run
  after this branch is pushed; its new checks have not run remotely yet.

All examples and tests use synthetic data. They verify behavior and integration,
not full-scale runtime or real-data recommendation quality.

## Try it after configuring Java/Spark

From the directory containing `pyproject.toml`, with an existing completed sample
ETL run at `artifacts/sample-etl`:

```sh
python -m pip install -e ".[spark]"
recsys als-train --data artifacts/sample-etl --output artifacts/als-demo --rank 2 --iterations 2 --blocks 2 --master "local[2]"
recsys als-recommend --model artifacts/als-demo --user-id 1 --k 3 --master "local[2]"
recsys als-evaluate --data artifacts/sample-etl --model artifacts/als-demo --output artifacts/als-demo-validation.json --master "local[2]"
```

Choose new output names when repeating the commands. See `docs/als.md` for
runtime setup, schemas, algorithm details, evaluation semantics, and limitations.
