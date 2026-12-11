# CinMatch

Personalized movie recommendations and analytics built on MovieLens, using
Python, SQL, PySpark, and scikit-learn.

CinMatch prepares ratings, trains local SVD or distributed ALS models, recommends
unseen movies, measures recommendation quality, and selects model settings using
validation data. **Approximately 60% of the planned deliverables are implemented
on the merged main branch.** This is a planning estimate, not a benchmark score.
Docker and real-data/full MovieLens 25M evidence account for the remaining work.

All executed examples so far use **synthetic data**. A 25M-interaction execution,
real-world recommendation quality, and a working container are not claimed.

## Windows PowerShell: run locally

Use Python 3.11–3.13 and open the folder containing `pyproject.toml` in VS Code.
The local demo and SVD experiments need neither Java nor Spark. Activation and
PowerShell execution-policy changes are unnecessary:

```powershell
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -e ".[ml]"

$demo = "artifacts/demo-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -m recsys demo --output $demo
& $py -m recsys recommend --model "$demo/model" --user-id 1 --k 3
& $py -m recsys evaluate --data "$demo/data" --model "$demo/model" --split validation --k 3
```

The bundled fixture has 12 synthetic interactions: six training, three
validation, and three test rows. Open `recommendations.json`, `evaluation.json`,
and `model/model.json` under the generated demo directory in VS Code.

## New: compare settings and select a validation model

Continue in the same PowerShell terminal:

```powershell
$experiment = "artifacts/experiment-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -m recsys experiment --data "$demo/data" --output $experiment --engine svd --ranks 1 2 --objective rmse --k 3

$selection = Get-Content "$experiment/summary.json" -Raw | ConvertFrom-Json
$bestModel = Join-Path $experiment $selection.best_model
& $py -m recsys recommend --model $bestModel --user-id 1 --k 3
```

Inspect `report.md` for a comparison table and `summary.json` for the selected
model and settings. Every trial keeps its model and evaluation report. Selection
uses training/validation only; test Parquet files stay unopened. Run final test
evaluation separately after you have finished choosing parameters.

The best candidate in a small grid is not necessarily better than popularity or
ready for production. Per-trial reports include the baseline for comparison.
See [experiment and ranking protocols](docs/experiments.md).

## What is available

| Command | Purpose | Extra runtime |
|---|---|---|
| `profile` | Stream-validate a ratings CSV and emit basic statistics | None |
| `etl` | Clean, deduplicate, split, and aggregate ratings with PySpark/SQL | Java 17+, `.[spark]` |
| `train`, `recommend`, `evaluate` | Local SVD modeling and recommendation metrics | `.[ml]` |
| `demo` | Run the synthetic local workflow | `.[ml]` |
| `als-train`, `als-recommend` | Distributed ALS fitting and saved-model inference | Java 17+, `.[spark]` |
| `als-evaluate` | All-row rating error plus bounded distributed ranking metrics | Java 17+, `.[spark]` |
| `experiment` | Validation-only parameter search and model selection | `.[ml]` for SVD; Java/`.[spark]` for ALS |

Core profiling uses the Python standard library. Optional dependencies are
installed only for the selected modeling/runtime path.

## Prepare MovieLens data with Spark

Download and extract [MovieLens 25M from GroupLens](https://grouplens.org/datasets/movielens/25m/)
separately and follow the dataset's included usage terms. Real-data ETL uses
`ratings.csv` and `movies.csv` from the same release. Downloads and generated
artifacts are ignored by Git; there is no automatic dataset download command.

With Java 17+ configured, these PowerShell commands run the **synthetic** ETL:

```powershell
& $py -m pip install -e ".[spark]"
$etl = "artifacts/etl-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -m recsys etl --ratings src/recsys/fixtures/ratings.csv --movies src/recsys/fixtures/movies.csv --output $etl --train-end 1000000060 --validation-end 1000000120 --buckets 2 --master "local[2]"
```

ETL writes partitioned Parquet interactions, training-only user/movie features,
genre analytics, quarantined records, and a provenance manifest. Split boundaries
are fixed global Unix timestamps. For real MovieLens, substitute the input paths
and choose appropriate boundaries. See [ETL semantics](docs/etl.md).

**Native Windows Spark also needs Hadoop filesystem support.** Installing the
Python extra alone does not configure Java or the Windows filesystem adapter.
The local integration checks used the existing Java adapter; Linux CI uses
standard Hadoop. See [ALS runtime requirements](docs/als.md).

## Train ALS and evaluate rankings

Continue with the completed `$etl` run and a configured Spark runtime:

```powershell
$model = "artifacts/als-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -m recsys als-train --data $etl --output $model --rank 2 --iterations 3 --blocks 2 --master "local[2]"
& $py -m recsys als-recommend --model $model --user-id 1 --k 3 --master "local[2]"
& $py -m recsys als-evaluate --data $etl --model $model --k 3 --threshold 4.0 --ranking-users 100 --max-pairs 10000000 --master "local[2]"
```

RMSE and warm/cold coverage use **every holdout interaction**. Precision@K and
Recall@K use an explicitly reported deterministic sample of relevant users,
scored against all training movies excluding their history. Cold movies remain
in recall denominators, and cold users receive the popularity fallback.
The candidate-pair budget is checked before cross joining users with movies.
Use `--skip-ranking` when only rating metrics are needed.

For validation-only ALS parameter selection:

```powershell
$alsExperiment = "artifacts/als-experiment-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -m recsys experiment --data $etl --output $alsExperiment --engine als --ranks 1 2 --regularizations 0.05 0.1 --iterations 3 --blocks 2 --objective recall_at_k --k 3 --master "local[2]"
```

Grids are limited to 12 trials. New output directories are required; failed runs
retain `INCOMPLETE` and partial artifacts. Models and evaluation reports include
settings, runtime versions, and source checksums.

## Tests

```powershell
& $py -m unittest discover -s tests -v

# Include Spark integration checks only after Java/filesystem setup:
$env:RECSYS_RUN_SPARK_TESTS = "1"
& $py -m unittest discover -s tests -v
```

Tests cover source integrity, train/holdout separation, known/cold users,
hand-calculated metrics, deterministic sampling, budget checks, saved-model
reloads, and validation-only experiment selection. Optional runtime tests are
skipped when their dependencies or opt-in flag are absent. See
[GitHub Actions](https://github.com/amalali44/Cin-Match/actions) for push and
pull-request CI results.

On macOS/Linux, create/activate a virtual environment using your shell, install
`python -m pip install -e ".[ml]"`, then run the same `recsys` commands. The
PowerShell variable/interpreter syntax above is Windows-specific.

## Completion and next milestones

This estimate weights the original project scope and counts implementation
verified on synthetic inputs. Full-scale evidence is a separate deliverable.

| Deliverable | Planned weight | Current credit |
|---|---:|---:|
| Package, CLI, fixtures, tests, CI | 5% | 5% |
| PySpark/SQL ETL, temporal splits, Parquet/features | 20% | 20% |
| Local SVD and distributed ALS training/inference | 20% | 20% |
| Metrics, baselines, bounded ranking, validation experiments | 15% | 15% |
| Docker training/inference with verified container CI | 20% | 0% |
| Real-data and full MovieLens 25M benchmark evidence | 20% | 0% |
| **Total planning estimate** | **100%** | **60%** |

Remaining work is Docker packaging and verification, real-data acquisition and
small-run validation, full-scale resource/performance testing, benchmark
publication, and final reproducibility documentation. Optional production
checkpoint/recovery support also remains outside the current CLI.
See the [roadmap](docs/roadmap.md), [local model guide](docs/modeling.md),
[ALS guide](docs/als.md), and [experiment guide](docs/experiments.md).
