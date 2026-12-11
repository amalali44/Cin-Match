# Review notes: ranking and experiment selection

Prepared December 8, 2026. Branch: `feature/ranking-experiments`.
Reviewed and approved for publication in four separate commits.

## Starting point and branch dependency

Pulled the latest main branch (`17ee832`). The previously published distributed
ALS milestone is not merged into main, so this branch builds on its latest
`feature/distributed-als` commit (`929f904`). Merge/review that prerequisite first,
or compare this milestone against the ALS branch to isolate today's changes.

## Contribution

- Distributed ALS Precision@K/Recall@K alongside the existing all-row RMSE and
  warm/cold coverage. ALS and popularity use identical ranking populations.
- Deterministic relevant-user sampling and an explicit candidate-pair budget,
  checked before the cross join. Candidates stay in Spark; only summaries reach
  the driver. Movie titles are omitted from cached score rows to reduce storage.
- Validation-only SVD/ALS parameter trials, objective selection, stable tie
  handling, per-trial model/evaluation artifacts, and winner metadata.
- Split-specific Parquet discovery: training and selection do not open test
  files, including their schema/footer metadata.
- Rewritten README with PowerShell setup, a Java-free demo/experiment path,
  Spark workflows, a command reference, and a weighted completion breakdown.
- Updated CI smoke flows, algorithm comments, and detailed experiment protocols.

## Review the evaluation decisions

Ranking defaults to at most 100 relevant users, selected by a recorded hash/seed
rule. It scores their full training catalog after excluding history. The report
states eligible/selected counts and whether sampling occurred. Cold users get
training popularity. Cold movies stay in recall denominators even though they
are outside the trained catalog. Precision divides by fixed K, including short
or empty lists. Undefined metrics remain null.

RMSE and warm/cold coverage still use every holdout interaction. The ranking
sample must not be described as the full dataset's ranking population. Default
budget is ten million candidate pairs, bounded before removing seen movies;
users must explicitly lower sample size or raise the budget if it is exceeded.

Experiments fit on training and choose parameters on validation only. They never
read/evaluate test rating files, never automatically refit on train+validation,
and retain every model. A bounded grid is limited to 12 trials. The selected
candidate may still perform worse than popularity; synthetic scores establish
functionality, not real-world quality.

## Verification completed

- Full 75-test regression suite passed, including Spark ranking, two-trial ALS
  selection, ETL, saved models, and the local SVD baseline.
- Hand-calculated ranking denominators, cold users/items, empty relevance,
  deterministic sampling, pre-cross-join budgets, partial-run markers, source
  changes, and objective directions are covered.
- Both engines completed validation selection with deliberately unreadable test
  Parquet files, proving the test partition stays sealed.
- Installed CLI smoke checks passed for demo → SVD experiments → selected-model
  recommendations, and ALS experiments → ranking evaluation on the existing
  Spark-generated synthetic ETL sample.
- Runtime: Python 3.13, Spark 4.0.1, Java 17, and the existing Windows filesystem
  adapter for Spark. Updated remote CI checks remain pending until publication.

Saved local review outputs:

```text
artifacts/svd-experiment-20261208/report.md
artifacts/svd-experiment-20261208/summary.json
artifacts/als-experiment-20261208/report.md
artifacts/als-experiment-20261208/summary.json
artifacts/als-ranking-20261208.json
```

## Completion estimate and remaining work

The README/roadmap allocate 5% to foundation, 20% to ETL, 20% to models, 15% to
evaluation/experiments, 20% to verified Docker workflows, and 20% to real-data/
full-scale evidence. The implemented core totals approximately **60%**. This is
an explicit planning estimate, not an independent audit, performance score, or
claim that 60% of MovieLens has been processed.

Docker execution/CI, real-data acquisition and small-run checks, full MovieLens
25M training/evaluation, resource measurements, benchmark publication, and final
container reproducibility remain uncredited. Production checkpoint/recovery
support is also outside the current CLI.

Approved commit sequence:

```text
Add experiment configuration and split-specific data loading
Add bounded distributed recommendation ranking metrics
Add validation-only model selection experiments
Document experiment workflows and project completion milestones
```

Read `docs/experiments.md` for full metric/selection semantics. Follow the README
PowerShell steps to run a Java-free local experiment before configuring Spark.
