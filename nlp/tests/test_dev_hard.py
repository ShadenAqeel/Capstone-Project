"""The hard development set (nlp/dev_hard/): rewritten sentences, the same labels, rebuilt without a model call."""
import csv
import json

import pytest

from nlp import data
from nlp.dev_hard import build_dev_hard as B
from nlp.extract.common import sentences

HARD = data.REPO_ROOT / "nlp" / "dev_hard"
DEV = data.REPO_ROOT / "nlp" / "dev"


def read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def claims():
    return read(HARD / "dev_claims.csv")


def test_only_val_projects_and_never_a_held_out_one(claims):
    used = {r["project_id"] for r in claims}
    assert used <= data.projects_in("val") and not used & data.held_out_projects()


def test_same_project_type_value_and_label_as_the_original(claims):
    original = {r["claim_id"]: r for r in read(DEV / "dev_claims.csv")}
    for row in claims:
        if row["template_id"] == "extra":
            continue
        o = original[row["claim_id"]]
        for column in ("report_file", "project_id", "claim_type", "claimed_value", "label", "true_value", "evidence_ref"):
            assert row[column] == o[column], (row["claim_id"], column)
        assert row["claim_text_ar"] != o["claim_text_ar"]


def test_added_claims_are_not_enough_evidence_and_never_none(claims):
    added = [r for r in claims if r["template_id"] == "extra"]
    assert added
    for row in added:
        assert row["label"] == "not_enough_evidence" and row["claim_type"] != "none" and not row["evidence_ref"]
    B.extra_rows()          # raises when a project's records name one of the invented items


def test_every_sentence_is_in_its_report_once_and_the_reader_agrees(claims):
    readings = json.loads(B.READINGS.read_text(encoding="utf-8"))["values"]
    for row in claims:
        text = (HARD / row["report_file"]).read_text(encoding="utf-8")
        assert text.count(row["claim_text_ar"]) == 1 and row["claim_text_ar"] in sentences(text), row["claim_id"]
        if row["claim_type"] != "none":
            read = readings[row["claim_id"]]
            assert read["sentence"] == row["claim_text_ar"]
            assert B.agrees(row["claim_type"], row["claimed_value"], read["value"]), row["claim_id"]


def test_part_a_is_d01_to_d10(claims):
    for row in claims:
        assert row["part"] == ("A" if int(row["report_file"][-6:-4]) <= 10 else "B")


def test_agreement_keeps_the_written_precision_and_needs_a_value():
    assert B.agrees("disbursed", "2.3", "2.3") and not B.agrees("disbursed", "2.3", "2.30")
    assert not B.agrees("pct", "86", "86.0") and B.agrees("indicator", "2,240", "2240")
    assert B.agrees("closing", "2014-12-31", "2014-12-31") and not B.agrees("closing", "2014-12-31", None)
    assert B.agrees("task_status", "In progress", "In Progress") and not B.agrees("rating", "Satisfactory", "High")


def test_rebuild_from_the_stored_answers_equals_the_committed_files(claims):
    reports, rows, _ = B.build()          # every answer is in rewrites.json: no model call
    assert rows == claims
    for name, text in reports.items():
        assert (HARD / name).read_text(encoding="utf-8") == text
