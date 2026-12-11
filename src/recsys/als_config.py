"""Spark-independent ALS configuration and content provenance."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from recsys.etl_config import fingerprint


@dataclass(frozen=True)
class ALSConfig:
    """Hyperparameters for explicit MovieLens ratings, rather than implicit clicks.

    Blocks control Spark's distributed user/item factor partitions. They are
    independent of the user_bucket partitions written by the ETL stage.
    """
    rank: int = 20
    iterations: int = 10
    regularization: float = 0.1
    seed: int = 42
    blocks: int = 4

    def validate(self):
        # Reject invalid settings before starting a JVM or scanning large inputs.
        # Positive regularization also keeps tiny/sparse training problems stable.
        for name, value, low, high in (("rank", self.rank, 1, 256),
                                       ("iterations", self.iterations, 1, 100),
                                       ("seed", self.seed, 0, 2**31 - 1),
                                       ("blocks", self.blocks, 1, 1024)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer between {low} and {high}")
        if not math.isfinite(self.regularization) or self.regularization <= 0:
            raise ValueError("regularization must be finite and greater than zero")

    def as_dict(self):
        return asdict(self)


def read_run(root: Path) -> dict:
    """Read the ETL completion contract without importing Spark or NumPy.

    A manifest alone is insufficient while INCOMPLETE is present: it may have
    been written immediately before a failed finalization step.
    """
    if (root / "INCOMPLETE").exists() or not (root / "manifest.json").is_file():
        raise ValueError("Require a completed ETL run with manifest.json and no INCOMPLETE marker")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported ETL manifest schema")
    summary = manifest.get("counts")
    counts = summary.get("splits") if isinstance(summary, dict) else None
    if not isinstance(counts, dict) or any(type(counts.get(name)) is not int or counts[name] < 0
                                          for name in ("train", "validation", "test")):
        raise ValueError("ETL manifest must declare nonnegative train/validation/test counts")
    return manifest


def source_signature(root: Path, split="train") -> dict:
    """Fingerprint one split and movie metadata without reading ratings into RAM.

    Hive directory names identify the split, including any nested user buckets.
    Training signatures deliberately omit holdout file contents so changing a
    validation rating cannot alter the model's training dependency set.
    Relative file names allow an unchanged ETL directory to be relocated.
    """
    read_run(root)
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown split")
    files = sorted(path for path in (root / "interactions").rglob("*.parquet")
                   if f"split={split}" in path.relative_to(root / "interactions").parts)
    files += sorted((root / "movies").rglob("*.parquet"))
    if not files:
        raise ValueError("ETL run is missing partitioned Parquet datasets")
    # Streaming SHA-256 adds sequential I/O but has no local 200k-row limit.
    # The existing fingerprint helper also detects edits made while hashing.
    return {"manifest_sha256": fingerprint(root / "manifest.json")["sha256"],
            "files": {path.relative_to(root).as_posix(): fingerprint(path)["sha256"] for path in files}}


def artifact_signature(root: Path) -> dict:
    """Hash factors, saved history, and item statistics as a single artifact set.

    model.json contains these hashes, so including it would create a circular
    dependency. Spark/Hadoop sidecars such as .crc and _SUCCESS are excluded;
    their contents are filesystem bookkeeping rather than learned model state.
    """
    return {path.relative_to(root).as_posix(): fingerprint(path)["sha256"]
            for path in sorted(root.rglob("*")) if path.is_file()
            and path.name not in ("model.json", "INCOMPLETE")
            and not any(part.startswith((".", "_")) for part in path.relative_to(root).parts)}
