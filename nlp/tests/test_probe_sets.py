"""The hand-written probe sets (nlp/dev_probe*/): val projects only, never a held-out project (rule 2).

Every folder named dev_probe* is checked, the ones added later included: the project_id column of its claims and
every project ID its reports name. On a failure only project IDs are printed, never a claim or a sentence.
"""
import csv

import pytest

from nlp import data
from nlp.extract.common import PROJECT_ID

PROBES = sorted(p for p in (data.REPO_ROOT / "nlp").glob("dev_probe*") if (p / "dev_claims.csv").exists())


def test_there_are_probe_sets():
    assert PROBES


@pytest.mark.parametrize("folder", PROBES, ids=lambda p: p.name)
def test_a_probe_set_uses_val_projects_only(folder):
    with open(folder / "dev_claims.csv", encoding="utf-8", newline="") as handle:
        used = {row["project_id"] for row in csv.DictReader(handle) if row["project_id"]}
    for report in (folder / "reports").rglob("*"):
        if report.is_file():
            used |= set(PROJECT_ID.findall(report.read_text(encoding="utf-8")))
    assert used, f"{folder.name}: no project found"
    assert sorted(used - data.projects_in("val")) == [], f"{folder.name}: projects outside the val split"
    assert sorted(used & data.held_out_projects()) == [], f"{folder.name}: held-out projects"
