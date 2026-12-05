"""The hard development set (nlp/dev_hard/): rewritten sentences, the same labels, rebuilt without a model call."""
import csv

import pytest

from nlp import data
from nlp.dev_hard import build_dev_hard as B
from nlp.extract.common import sentences
from nlp.schema import normalize_value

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


def test_every_sentence_is_in_its_report_once_and_states_its_value(claims):
    for row in claims:
        text = (HARD / row["report_file"]).read_text(encoding="utf-8")
        assert text.count(row["claim_text_ar"]) == 1 and row["claim_text_ar"] in sentences(text), row["claim_id"]
        value = normalize_value(row["claim_type"], row["claimed_value"])
        places = B.decimals(row["claimed_value"] or "0")
        assert B.states_value(row["claim_type"], value, row["claim_text_ar"], places), row["claim_id"]


def test_a_number_must_keep_its_precision():
    assert B.states_value("disbursed", 2.3, "صُرف ما مجموعه 2.3 مليون دولار.", 1)
    assert not B.states_value("disbursed", 2.3, "صُرف ما مجموعه 2.30 مليون دولار.", 1)
    assert not B.states_value("pct", 86.0, "بلغت نسبة الصرف 86.0%.", 0)


def test_rebuild_from_the_stored_answers_equals_the_committed_files(claims):
    reports, rows, _ = B.build()          # every answer is in rewrites.json: no model call
    assert rows == claims
    for name, text in reports.items():
        assert (HARD / name).read_text(encoding="utf-8") == text
