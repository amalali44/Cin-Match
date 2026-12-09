# Ranking evaluation and validation-only experiments

This milestone adds distributed ranking metrics to ALS and a reproducible
parameter-trial workflow for either the local SVD baseline or Spark ALS. It does
not supply Docker, download MovieLens, or establish full-scale benchmark results.

## Validation-only selection

```sh
recsys experiment --data artifacts/model-demo/data --output artifacts/svd-experiment --engine svd --ranks 1 2 --objective rmse --k 3
recsys experiment --data artifacts/sample-etl --output artifacts/als-experiment --engine als --ranks 2 4 --regularizations 0.05 0.1 --iterations 3 --blocks 2 --objective recall_at_k --k 10 --master "local[2]"
```

Train each candidate on the existing training partition and evaluate only its
existing validation partition. There is no new random split, test-fold tuning,
train+validation refit, or automatic final-test evaluation. The selection runner
does not open test Parquet files, including their schema/footer metadata. Input
readers discover the requested split directly instead of discovering all files
and filtering afterward.

The CLI does not accept `--split test` for experiments. Test counts can appear
in the ETL manifest metadata, but test rating contents are neither hashed nor
read. Tests exercise selection with deliberately unreadable test files.

Objectives are `rmse` (minimize all-row RMSE with fallback), `precision_at_k`, and
`recall_at_k` (maximize). Undefined ranking metrics are not selectable. When no
trial has a finite objective, the run fails without claiming a winner. Stable
ties use the earliest trial ID from the sorted parameter grid. SVD effective
rank can be lower than the requested rank; both are recorded in the trial data.

SVD varies rank while keeping the seed fixed (default 42). ALS varies rank and positive
regularization while holding iteration count, factor blocks, and seed fixed.
Duplicate/invalid grid values and grids above 12 trials are rejected. ALS trials
share a Spark session and run sequentially to bound resource use.

The selected trial is the best candidate within this grid under this validation
protocol. The report can still show popularity performing better. It is not a
claim of a globally optimal model or test-set performance.

## Output contract

Each new experiment directory contains:

```text
trial-001/model/          Saved model and its runtime/source metadata
trial-001/evaluation.json Full model and baseline validation report
trial-002/...             Remaining candidates
trials.json              Incrementally written trial records
summary.json             Selection objective, winner, paths, source signatures
report.md                Human-readable validation comparison table
```

`summary.json` records `selection_split: validation` and `test_evaluated: false`.
`best_model` is relative to the experiment directory; the winning artifacts are
retained in place rather than copied. Model metadata stores dependency/runtime
versions, factors, training history, and checksums as appropriate to its engine.

Require `summary.json` **and no `INCOMPLETE` marker** before treating an experiment
as completed. Existing outputs are refused, and outputs cannot be nested inside
ETL inputs. Failed runs retain models/reports already produced and the incomplete
marker; choose a fresh directory to retry. There is no automatic resume or cleanup.

Training/catalog and validation source signatures are frozen across trials and
checked after each evaluation. An edit fails the run rather than comparing
models against different data. Timing includes fitting and evaluation overhead;
the synthetic timing values are not full-scale performance evidence.

## Distributed ALS ranking

```sh
recsys als-evaluate --data artifacts/sample-etl --model artifacts/als-model --split validation --k 10 --threshold 4.0 --ranking-users 100 --max-pairs 10000000 --seed 42 --master "local[2]"
```

Rating metrics retain the original all-holdout behavior: RMSE with fallback,
warm-only RMSE, cold/warm counts, and warm coverage. Ranking runs separately on
users with at least one held-out rating at or above the relevance threshold.

Relevant users are ordered by `xxhash64(userId, seed)`, then user ID. At most
`--ranking-users` are selected (default 100). The report records eligible and
selected counts, seed, sampling rule, and whether sampling occurred. Reusing
the same data, seed, and Spark environment selects the same users. Models in
one ALS experiment use the same ranking settings and population.

Each selected user is evaluated against **all training movies**, after removing
their training history. This is full-catalog scoring for selected users, not
negative-item sampling. Catalog-only/cold movies are excluded from candidates
but remain in relevant-item recall denominators. Cold users receive exactly
the training-popularity ordering used by inference: count, mean, then movie ID.
Known users sort by raw ALS score, then movie ID. Invalid known-user scores are
excluded. The popularity comparator uses the same users, candidates, and history.

Before building candidates, the evaluator checks:

```text
selected users × number of training movies <= max_pairs
```

This conservative upper bound precedes history removal. Default budget is ten
million pairs; the accepted range is 1–100 million. Exceeding it fails explicitly
with guidance to reduce user count or deliberately raise the budget. The user
limit is 1–10,000; K is 1–100. These are workload guards, not a guarantee of peak
memory or runtime. Only aggregate metric scalars return to the driver.

Precision divides each user's hits by fixed K even for short/empty lists.
Recall divides by all of that user's relevant holdout movies, including cold
items. Both are macro-averaged over selected relevant users. Users without any
returned items contribute zero; users without relevant ratings are outside
the ranking population. If that population is empty, ranking metrics are null
and evaluated-user count is zero. All-row rating metrics are still reported.

Use `--skip-ranking` on `als-evaluate` for rating metrics only. Experiments always
compute ranking metrics as part of their per-trial comparison. Local SVD
evaluation uses all relevant local holdout users within its existing row/user/
candidate limits; ALS sampling flags do not apply to SVD. Selection compares
candidates within the chosen engine, not mismatched SVD/ALS populations.

## Final test evaluation

After choosing parameters, select the saved winner from `summary.json` and run
the matching `evaluate` or `als-evaluate` command with `--split test`. Keep that
result separate from the validation comparison. Changing settings after viewing
test results means the test set is no longer an untouched final holdout.

## Scope and completion

The project's weighted planning estimate is approximately 60%: foundation 5%,
ETL 20%, models 20%, and evaluation/experiments 15%. Docker verification and
real-data/full-scale evidence carry the remaining 40%. The estimate tracks
deliverables, not the percentage of production risk eliminated or dataset rows
already processed. Current acceptance checks use synthetic data.
