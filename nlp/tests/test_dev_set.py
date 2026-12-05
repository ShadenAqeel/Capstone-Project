"""The development set (SPEC step 1): built from val projects only, shaped like the test, labels true to the records.

These tests read the committed files under nlp/dev/ and check them against data/ independently of the builder,
except the last one, which rebuilds the set and compares.
"""
import csv
from collections import Counter
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import pytest
import yaml

from nlp import data
from nlp.schema import CLAIM_TYPES, normalize_value

DEV = data.REPO_ROOT / "nlp" / "dev"


def read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def claims():
    return read(DEV / "dev_claims.csv")


@pytest.fixture(scope="module")
def portfolio():
    return read(DEV / "dev_portfolio.csv")


@pytest.fixture(scope="module")
def templates():
    with open(DEV / "templates.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_only_val_projects_and_never_a_held_out_one(claims, portfolio):
    used = {r["project_id"] for r in claims} | {r["project_id"] for r in portfolio}
    assert used <= data.projects_in("val")
    assert not used & data.held_out_projects()


def test_shaped_like_the_test(claims):
    by_report: dict[str, list[dict]] = {}
    for row in claims:
        by_report.setdefault(row["report_file"], []).append(row)
    for rows in by_report.values():
        assert len(rows) == 5
        assert Counter(r["label"] for r in rows) == {"consistent": 2, "contradicting": 2, "not_enough_evidence": 1}
        assert len({r["project_id"] for r in rows}) == 1
    assert set(r["claim_type"] for r in claims) == set(CLAIM_TYPES)
    for row in claims:                                     # as in the test: no evidence exactly for type none
        assert (row["claim_type"] == "none") == (row["label"] == "not_enough_evidence") == (row["evidence_file"] == "")
    assert len({r["claim_id"] for r in claims}) == len(claims)


def test_every_claim_is_once_in_its_report(claims):
    for row in claims:
        text = (DEV / row["report_file"]).read_text(encoding="utf-8")
        assert text.count(row["claim_text_ar"]) == 1, row["claim_id"]


def test_claimed_values_have_the_type_s_form(claims):
    for row in claims:
        value = normalize_value(row["claim_type"], row["claimed_value"])
        assert (value is None) == (row["claim_type"] == "none"), row["claim_id"]


def record_value(row, reports, facts, portfolio):
    """The value at evidence_ref, looked up here without the builder."""
    if row["evidence_file"] == "reports.csv":
        doc, column = row["evidence_ref"].split(":")
        return reports[doc][column]
    if row["evidence_file"] == "facts.csv":
        doc, section, item, field = row["evidence_ref"].split("|")
        return facts[(doc, section, item, field)]
    task, column = row["evidence_ref"].split(":")
    return portfolio[task][column]


def agrees(claim_type, claimed, record) -> bool:
    """SPEC step 3: numbers at the precision written, dates and text exactly."""
    if CLAIM_TYPES[claim_type] == "number":
        places = len(claimed.split(".")[1]) if "." in claimed else 0
        quantum = Decimal(1).scaleb(-places)
        return Decimal(record.replace(",", "")).quantize(quantum, rounding=ROUND_HALF_UP) == Decimal(claimed)
    return normalize_value(claim_type, claimed) == normalize_value(claim_type, record)


def test_labels_are_true_to_the_records(claims, portfolio):
    folder = data.data_dir()
    docs = {r["evidence_ref"].split(":")[0].split("|")[0] for r in claims if r["evidence_file"] in ("reports.csv", "facts.csv")}
    reports = {r["doc_id"]: r for r in data.read_csv(folder / "reports.csv") if r["doc_id"] in docs}
    facts = {(f["doc_id"], f["section"], f["item"], f["field"]): f["value"]
             for f in data.read_csv(folder / "facts.csv") if f["doc_id"] in docs}
    tasks = {r["task_id"]: r for r in portfolio}
    for row in claims:
        if row["label"] == "not_enough_evidence":
            continue
        record = record_value(row, reports, facts, tasks)
        assert record == row["true_value"], row["claim_id"]
        assert agrees(row["claim_type"], row["claimed_value"], record) == (row["label"] == "consistent"), row["claim_id"]
        assert (row["error_type"] == "") == (row["label"] == "consistent"), row["claim_id"]


def test_evidence_is_the_project_s_latest_report(claims):
    latest: dict[str, tuple] = {}
    for r in data.read_csv(data.data_dir() / "reports.csv"):
        key = (r["report_date"], float(r["seq_no"] or 0), r["doc_id"])
        if r["project_id"] in data.projects_in("val") and key > latest.get(r["project_id"], ("",)):
            latest[r["project_id"]] = key
    for row in claims:
        if row["evidence_file"] in ("reports.csv", "facts.csv"):
            assert row["evidence_ref"].split(":")[0].split("|")[0] == latest[row["project_id"]][2], row["claim_id"]


def test_portfolio_statuses_follow_the_plan(portfolio):
    for task in portfolio:
        start, finish, status_date = (date.fromisoformat(task[k]) for k in ("planned_start", "planned_finish", "status_date"))
        expected = "Completed" if finish <= status_date else "In progress" if start <= status_date else "Not started"
        assert task["status"] == expected, task["task_id"]


def test_wordings(claims, templates):
    for claim_type, wordings in templates["templates"].items():
        assert len(wordings) >= 3, claim_type
        assert sum(bool(w.get("dev_only")) for w in wordings) == 1, claim_type
    ids = {w["id"] for wordings in templates["templates"].values() for w in wordings}
    assert {r["template_id"] for r in claims} <= ids


def test_the_files_are_what_the_builder_writes(claims, portfolio):
    from nlp.dev import build_dev
    reports, rows, tasks = build_dev.build()
    assert [{k: str(v) for k, v in r.items()} for r in rows] == claims
    assert [{k: str(v) for k, v in t.items()} for t in tasks] == portfolio
    for name, text in reports.items():
        assert (DEV / name).read_text(encoding="utf-8") == text
    assert sorted(p.name for p in (DEV / "reports").glob("*.txt")) == sorted(n.split("/")[1] for n in reports)
