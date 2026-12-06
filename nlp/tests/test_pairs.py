"""Training pairs (nlp/verify/pairs.jsonl): only train projects, no dev-only wording, no development sentence, labels
that agree with the rules, and the notebook built from these very pairs. If a leakage test fails, stop: weights
trained on these pairs would have seen the development or test projects."""
import json

import nbformat
import pytest

from nlp import data
from nlp.data import REPO_ROOT, read_csv
from nlp.schema import normalize_value
from nlp.verify import nli, pairs
from nlp.verify.rules import agrees

pytestmark = pytest.mark.skipif(not pairs.PAIRS.exists(), reason="pairs.jsonl not built yet")


@pytest.fixture(scope="module")
def rows():
    with open(pairs.PAIRS, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_only_train_projects(rows):
    used = {r["project"] for r in rows}
    assert used <= data.projects_in("train")
    assert not used & data.projects_in("val")
    assert not used & data.held_out_projects()
    assert not used & data.projects_in("test")


def test_the_development_projects_are_val_projects():
    """Why train-only is enough: both development sets are built from val projects."""
    for folder in ("dev", "dev_hard"):
        used = {r["project_id"] for r in read_csv(REPO_ROOT / "nlp" / folder / "dev_claims.csv")}
        assert used <= data.projects_in("val")


def test_no_dev_only_template(rows):
    hidden = pairs.dev_only_ids()
    assert hidden and not {r["template_id"] for r in rows} & hidden


def test_no_development_sentence_and_no_development_task(rows):
    dev = {r["claim_text_ar"].strip() for f in ("dev", "dev_hard")
           for r in read_csv(REPO_ROOT / "nlp" / f / "dev_claims.csv")}
    same = [r["pair_id"] for r in rows if r["hypothesis"].strip() in dev]
    assert not same, f"pairs whose sentence is a development sentence: {same}"
    dev_tasks = {t["task_name"] for t in read_csv(REPO_ROOT / "nlp" / "dev" / "dev_portfolio.csv")}
    _, pv = pairs.vocab()
    assert not {t["en"] for t in pv["tasks"]} & dev_tasks


def test_parts_are_split_by_project(rows):
    fit = {r["project"] for r in rows if r["part"] == "fit"}
    check = {r["project"] for r in rows if r["part"] == "check"}
    assert fit and check and not fit & check


def test_labels_by_construction_agree_with_the_rules(rows):
    """Own-record pairs: consistent passes the rules' comparison, contradicting fails it."""
    wrong = []
    for r in rows:
        if r["negative"] != "own":
            continue
        claim = {"claim": r["hypothesis"], "value": normalize_value(r["type"], r["value"])}
        if agrees(r["type"], claim, r["record_value"]) is not (r["label"] == "consistent"):
            wrong.append(r["pair_id"])
    assert not wrong, wrong[:10]


def test_three_labels_and_nli_names(rows):
    assert {r["label"] for r in rows} == set(pairs.NLI_LABEL)
    assert all(pairs.NLI_LABEL[r["label"]] == r["nli_label"] for r in rows)


def test_text_values_are_checked_without_the_terms_table(monkeypatch):
    """A rating said in a wording terms.yaml lacks is kept when the reader returns the record value."""
    import nlp.extract.common as common

    def no_terms(*args, **kwargs):
        raise AssertionError("terms.yaml was consulted")
    monkeypatch.setattr(common, "terms", no_terms)
    monkeypatch.setattr(common, "find_term", no_terms)
    claim = {"type": "rating", "value": "Moderately Satisfactory"}
    sentence = "جاء أداء التنفيذ في المنطقة الوسطى بين الجيد والمتواضع."
    assert pairs.keep_rewrite(claim, sentence, "Moderately Satisfactory") == ""
    assert pairs.keep_rewrite(claim, sentence, "Satisfactory") == "reader read another value"
    assert pairs.keep_rewrite(claim, sentence, None) == "reader found no allowed value"


def test_numbers_and_dates_are_read_back():
    assert pairs.keep_rewrite({"type": "pct", "value": "45.30"}, "بلغت النسبة 45.30 في المائة.", None) == ""
    assert pairs.keep_rewrite({"type": "pct", "value": "45.30"}, "بلغت النسبة 45.3 في المائة.", None) != ""
    assert pairs.keep_rewrite({"type": "closing", "value": "2029-06-30"}, "يغلق المشروع في 30 يونيو 2029.", None) == ""
    assert pairs.keep_rewrite({"type": "closing", "value": "2029-06-30"}, "يغلق المشروع في 30 يوليو 2029.", None) != ""


def test_the_notebook_embeds_these_pairs_and_saves_the_first_seed():
    path = REPO_ROOT / "nlp" / "train_nli.ipynb"
    if not path.exists():
        pytest.skip("notebook not written yet")
    from nlp.verify import make_notebook, train_local

    with open(path, encoding="utf-8") as handle:
        cells = [c.source for c in nbformat.read(handle, as_version=4).cells if c.cell_type == "code"]
    source = "\n".join(cells)
    assert f"PAIRS_SHA256 = {nli.sha256_of(pairs.PAIRS)!r}" in source
    assert f"HP = {make_notebook.hyperparameters()!r}" in source
    assert "SAVE_SEED = SEEDS[0]" in source
    assert make_notebook.hyperparameters()["revision"] == nli.cfg()["revision"]
    # one source for the training code: the notebook cell is nli_train.py, which train_local imports
    training = make_notebook.TRAINING_CODE.read_text(encoding="utf-8")
    assert training in cells, "the notebook's training cell is not nlp/verify/nli_train.py: run make_notebook"
    assert train_local.nli_train.__file__.endswith("nli_train.py") and train_local.hyperparameters is make_notebook.hyperparameters
    assert "if seed == save_seed:" in training and training.count("model.save_pretrained(") == 1


def test_summary_names_the_pairs_file():
    summary = json.loads(pairs.SUMMARY.read_text(encoding="utf-8"))
    assert summary["pairs_sha256"] == nli.sha256_of(pairs.PAIRS)
