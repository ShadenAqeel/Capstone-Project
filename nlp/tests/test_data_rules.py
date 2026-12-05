"""Which projects Member 2 may learn from. If one of these fails, stop: a training set built now would leak the test."""
import csv

from nlp import data


def test_held_out_projects_are_the_demo_portfolio():
    held = data.held_out_projects()
    assert len(held) == 4 and all(p.startswith("P") for p in held)


def test_the_test_set_uses_only_held_out_projects():
    """Reads one column of the test file, the project ID, and nothing else."""
    with open(data.data_dir() / "test_claims.csv", encoding="utf-8-sig", newline="") as handle:
        projects = {row["project_id"] for row in csv.DictReader(handle)}
    assert projects <= data.held_out_projects()


def test_no_held_out_project_is_in_train_or_val():
    held = data.held_out_projects()
    for part in ("train", "val", "test"):
        assert not (data.projects_in(part) & held)
    assert len(data.projects_in("train")) > 100 and len(data.projects_in("val")) > 10


def test_member1_split_alone_would_leak():
    """Why the rule exists: Member 1's split puts held-out projects in train or val."""
    split = {row["project_id"]: row["split"] for row in data.read_csv(data.data_dir() / "reports.csv")}
    assert any(split[p] in ("train", "val") for p in data.held_out_projects())
