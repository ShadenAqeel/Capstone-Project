"""Where the team data is, and which projects Member 2 may learn from.

The final test (data/test_claims.csv and data/arabic_reports/) is built on the four projects of
data/demo_portfolio.csv. Three of them are in the 'train' split of reports.csv, so the split column
alone does not keep the test evidence out of training. Rule: nothing about a held-out project is used
to build training or development examples.
"""
import csv
import os
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(10**9)


def data_dir() -> Path:
    return Path(os.environ.get("PMO_DATA_DIR") or REPO_ROOT / "data").resolve()


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=4)
def held_out_projects(folder: Path | None = None) -> frozenset[str]:
    """Projects whose records are test evidence: every project of the demo portfolio."""
    folder = folder or data_dir()
    return frozenset(row["project_id"] for row in read_csv(folder / "demo_portfolio.csv"))


@lru_cache(maxsize=4)
def project_split(folder: Path | None = None) -> dict[str, str]:
    """project_id -> 'train' | 'val' | 'test' | 'held_out'. Held-out projects override Member 1's split."""
    folder = folder or data_dir()
    held = held_out_projects(folder)
    split = {row["project_id"]: row["split"] for row in read_csv(folder / "reports.csv")}
    return {project: ("held_out" if project in held else part) for project, part in split.items()}


def projects_in(part: str, folder: Path | None = None) -> frozenset[str]:
    """Projects usable for 'train' or 'val' examples (never a held-out project)."""
    if part not in ("train", "val", "test"):
        raise ValueError("part is 'train', 'val' or 'test'")
    return frozenset(p for p, s in project_split(folder or data_dir()).items() if s == part)
