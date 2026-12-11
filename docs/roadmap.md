# Implementation roadmap

Land each milestone in a separate commit when its implementation and checks are
complete. Commit dates reflect when the work actually occurs.
Use a separate `feature/` branch for each milestone and review its diff before
committing and pushing. The ETL milestone was merged through `core-features`.

## Completion estimate for the current development branch

Approximately **60% of planned deliverables** are implemented and checked on
synthetic data. This planning allocation separates implementation from Docker
verification and real-data/full-scale evidence; it is not a benchmark or an
independent audit. Remote CI for new work remains pending until publication.

| Scope | Weight | Implemented credit |
|---|---:|---:|
| Foundation | 5% | 5% |
| PySpark/SQL data preparation | 20% | 20% |
| SVD and distributed ALS models/inference | 20% | 20% |
| Evaluation and validation experiments | 15% | 15% |
| Verified Docker training/inference | 20% | 0% |
| Real-data and full MovieLens 25M evidence | 20% | 0% |
| **Total** | **100%** | **60%** |

The ALS implementation is currently on `feature/distributed-als`, while the
ranking/experiment milestone builds on it in `feature/ranking-experiments`.
Main does not yet include these branches. Review/merge them in dependency order.

## 1. Project foundation — implemented

- Installable Python package, CLI, explicit data contract, streaming profile.
- Synthetic fixture, validation tests, CI, and dataset attribution.

Acceptance: installation, sample command, invalid-input checks, and tests pass.

## 2. PySpark + SQL ETL — implemented and reviewed

- Explicit schemas, invalid-row quarantine, deterministic deduplication.
- Metadata joins and SQL user/movie feature and genre/popularity aggregations.
- Partitioned Parquet and data-quality counts with dataset fingerprints.
- Global temporal train/validation/test boundaries; training-only features.

Acceptance: integration tests verify deduplication, split isolation, schema,
partition outputs, and feature statistics without holdout leakage.

## 3. Collaborative filtering — local baseline implemented and reviewed

- Implemented: bounded scikit-learn SVD baseline, saved factors, parameters,
  source signatures, runtime versions, and a fixed seed.
- Implemented: inference with seen-item exclusion and popularity cold-start fallback.
- Implemented and reviewed: distributed Spark ALS training, saved-model
  inference, seen-item exclusion, and training-popularity cold-start fallback.
- Implemented and reviewed: validation-only bounded SVD/ALS parameter trials
  with retained models, reproducible settings, and stable model selection.
- Future production enhancement: checkpoint/recovery support for long ALS jobs.
- Exclude rated items and define cold-start behavior for new users/items.

Acceptance: train/save/reload/infer test and unseen-item checks pass.

## 4. Evaluation and analytics — local metrics implemented and reviewed

- Precision@K and Recall@K with relevance threshold and fixed K.
- Document candidate universe, macro averaging, and empty-user behavior.
- RMSE plus prediction coverage to expose cold-start omissions.
- Record baseline comparisons, split counts, and experiment manifests.

The local SVD/popularity comparison, ranking metrics, fallback/warm RMSE, and
coverage are implemented. Distributed ALS rating RMSE and warm/cold coverage
are implemented and reviewed. Distributed ranking metrics with deterministic
user sampling, candidate budgets, and validation experiment reports are
implemented and reviewed. Real-data benchmarks remain.

Acceptance: hand-calculated metric fixtures and held-out experiment artifacts.
Selection acceptance also requires proving that test Parquet is never opened;
tests use deliberately unreadable test partitions for both engines.

## 5. Docker training and inference

- Pin Python, Java, Spark, and ML dependencies in a container runtime.
- Mount data/artifacts and expose training, evaluation, and inference commands.
- Container smoke test in CI and full MovieLens execution/resource guidance.

Acceptance: a clean container trains, evaluates, reloads, and recommends.

## 6. Full-scale evidence

Run the actual MovieLens 25M data on recorded hardware and configuration.
Publish measured row counts, runtime, metrics, coverage, and reproducibility
instructions before describing 25M interactions as a completed result.
