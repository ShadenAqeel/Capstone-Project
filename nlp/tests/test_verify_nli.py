"""NLI verifiers and hybrid: candidates, record sentences, the decision rule, missing weights. No model is loaded,
except in the one slow test."""
import json

import pytest

from nlp.schema import check_verdict
from nlp.tests.test_verify_rules import TABLES
from nlp.verify import hybrid, nli


def claim(sentence, claim_type, value=None, project="P000001"):
    return {"claim": sentence, "project": project, "type": claim_type, "value": value, "date": None}


class FakeScorer:
    """Scores from a function of (premise, hypothesis); counts the pairs it was asked about."""

    def __init__(self, fn):
        self.fn, self.asked, self.key = fn, 0, "fake"

    def scores(self, pairs):
        self.asked += len(pairs)
        return [self.fn(p, h) for p, h in pairs]


def test_record_sentences_are_english_and_carry_the_value():
    assert nli.record_sentence("closing", {"value": "2032-12-31"}) == \
        "The project's closing date currently in force is 31 December 2032."
    assert nli.record_sentence("indicator", {"value": "1,250.00", "field": "current", "item": "Teachers trained",
                                             "unit": "Number"}) == \
        'The current value of the indicator "Teachers trained" is 1250.'
    assert nli.record_sentence("pct", {"value": "61.270"}) == "61.27 percent of the project's financing has been disbursed."
    assert nli.with_unit("45.50", "Percentage") == "45.5 percent"
    assert nli.with_unit("2024-09-30", "date") == "30 September 2024"


def test_candidates_follow_project_and_type():
    found, _ = nli.candidates(claim("x", "indicator"), TABLES)
    refs = {c.evidence["ref"] for c in found}
    assert refs == {"D2|indicator|Schools rehabilitated|current", "D2|indicator|Schools rehabilitated|target",
                    "D2|indicator|Teachers trained in new curriculum|current"}          # latest report only
    ratings, _ = nli.candidates(claim("x", "rating"), TABLES)
    assert [c.evidence["ref"] for c in ratings] == ["D2:pdo_curr", "D2:ip_curr", "D2:risk_curr"]
    tasks, _ = nli.candidates(claim("x", "task_status"), TABLES)
    assert [c.evidence["value"] for c in tasks] == ["Completed", "Not started"]
    none, why = nli.candidates(claim("x", "pct", project="P000002"), TABLES)
    assert none == [] and "no pct_disbursed" in why


def test_none_and_missing_project_need_no_model():
    scorer = FakeScorer(lambda p, h: [1.0, 0.0, 0.0])
    for c in (claim("عقد الفريق ورشة عمل.", "none"), claim("x", "pct", project=None)):
        ranked, why = nli.scored(c, TABLES, scorer)
        assert ranked == [] and check_verdict(nli.decide(ranked, why, 0.5))["label"] == "not_enough_evidence"
    assert scorer.asked == 0


@pytest.mark.parametrize("probs, tau, label", [
    ([0.7, 0.2, 0.1], 0.5, "consistent"),
    ([0.1, 0.2, 0.7], 0.5, "contradicting"),
    ([0.3, 0.6, 0.1], 0.5, "not_enough_evidence"),          # 1 - P(neutral) = 0.4 < tau
    ([0.3, 0.6, 0.1], 0.3, "consistent"),
])
def test_the_decision_rule(probs, tau, label):
    ranked, why = nli.scored(claim("بلغت نسبة الصرف 61%.", "pct", 61.0), TABLES, FakeScorer(lambda p, h: probs))
    verdict = check_verdict(nli.decide(ranked, why, tau))
    assert verdict["label"] == label
    assert (verdict["evidence"] is None) == (label == "not_enough_evidence")


def test_the_record_the_claim_is_about_wins():
    def fn(premise, hypothesis):
        return [0.1, 0.1, 0.8] if "target value" in premise else [0.05, 0.9, 0.05]
    ranked, why = nli.scored(claim("x", "indicator", 12.0), TABLES, FakeScorer(fn))
    verdict = nli.decide(ranked, why, 0.5)
    assert verdict["label"] == "contradicting" and verdict["evidence"]["ref"].endswith("|target")


def test_hybrid_lets_the_rules_compare_the_chosen_record():
    def fn(premise, hypothesis):                 # the model picks the target row and says "contradiction"
        return [0.1, 0.1, 0.8] if "Schools rehabilitated\" is 40" in premise else [0.0, 1.0, 0.0]
    ranked, why = nli.scored(claim("x", "indicator", 40.0), TABLES, FakeScorer(fn))
    verdict = hybrid.choose_and_compare(claim("المستهدف ٤٠ مدرسة.", "indicator", 40.0), ranked, why, 0.5)
    assert verdict["label"] == "consistent"      # the rules decide the value, not the model's contradiction
    assert hybrid.choose_and_compare(claim("x", "indicator", 40.0), ranked, why, 0.95)["label"] == "not_enough_evidence"


def test_hybrid_single_record_types_never_call_the_model(monkeypatch):
    def boom():
        raise AssertionError("the model was asked")
    monkeypatch.setattr(nli, "finetuned_scorer", boom)
    verdict = hybrid.verify(claim("بلغت نسبة الصرف 61%.", "pct", 61.0), TABLES)
    assert verdict["label"] == "consistent"


def test_missing_weights_stop_with_a_message(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="train_nli.ipynb"):
        nli.check_finetuned(tmp_path)
    monkeypatch.setattr(nli, "finetuned_dir", lambda: tmp_path / "absent")
    nli.finetuned_scorer.cache_clear()
    with pytest.raises(SystemExit, match="not at"):
        nli.verify_finetuned(claim("x", "rating", "satisfactory"), TABLES, tau=0.5)
    with pytest.raises(SystemExit, match="not at"):
        hybrid.verify(claim("x", "rating", "satisfactory"), TABLES, tau=0.5)


def test_weights_from_other_pairs_or_revision_are_refused(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"x")
    report = {"revision": nli.cfg()["revision"], "pairs_sha256": "0" * 64}
    (tmp_path / "train_report.json").write_text(json.dumps(report), encoding="utf-8")
    if nli.PAIRS_FILE.exists():
        with pytest.raises(SystemExit, match="other pairs"):
            nli.check_finetuned(tmp_path)
    report["pairs_sha256"] = nli.sha256_of(nli.PAIRS_FILE) if nli.PAIRS_FILE.exists() else "0" * 64
    report["revision"] = "main"
    (tmp_path / "train_report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit, match="revision"):
        nli.check_finetuned(tmp_path)


def test_unset_threshold_is_an_error(monkeypatch):
    monkeypatch.setitem(nli.cfg(), "tau_finetuned", None)
    with pytest.raises(SystemExit, match="part A"):
        nli.threshold("tau_finetuned")


@pytest.mark.slow
def test_the_pinned_checkpoint_reads_arabic_against_english():
    scorer = nli.zero_shot_scorer()
    scorer.cache = {}                         # score it now, not from the cache
    p = scorer.scores([("The project's closing date currently in force is 30 June 2029.",
                                        "تاريخ إغلاق المشروع هو 30 يونيو 2029.")])[0]
    assert p[0] > max(p[1], p[2])
    assert next(scorer._model.parameters()).dtype.is_floating_point and str(next(scorer._model.parameters()).dtype) == "torch.float32"


def test_a_missing_pairs_file_is_an_error(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"x")
    (tmp_path / "train_report.json").write_text(json.dumps({"revision": nli.cfg()["revision"]}), encoding="utf-8")
    monkeypatch.setattr(nli, "PAIRS_FILE", tmp_path / "absent.jsonl")
    with pytest.raises(SystemExit, match="cannot be checked"):
        nli.check_finetuned(tmp_path)


# ---------------------------------------------------------------- step 4b round 2: status records in both tables

def test_a_status_claim_is_paired_with_tasks_and_action_items():
    scorer = FakeScorer(lambda p, h: [0.0, 1.0, 0.0])
    ranked, _ = hybrid.status_scored(claim("x", "task_status", "Completed"), TABLES, scorer)
    refs = {c.evidence["ref"] for c, _ in ranked}
    assert refs == {"T1:status", "T2:status", "D2|action_plan|Publish procurement plans online|status",
                    "D2|action_plan|Hire environmental specialist|status"}
    assert scorer.asked == 4


@pytest.mark.parametrize("claim_type", ["task_status", "action_status"])
def test_the_record_found_decides_whichever_table_it_is_in(monkeypatch, claim_type):
    def about_the_action(premise, hypothesis):      # the model says the claim is about the action-plan item
        return [0.6, 0.1, 0.3] if "Publish procurement plans online" in premise else [0.0, 1.0, 0.0]
    monkeypatch.setattr(nli, "finetuned_scorer", lambda: FakeScorer(about_the_action))
    verdict = check_verdict(hybrid.verify(claim("x", claim_type, "Completed"), TABLES, tau=0.5))
    assert verdict["label"] == "contradicting" and verdict["evidence"]["file"] == "facts.csv"   # record: In Progress

    def about_the_task(premise, hypothesis):
        return [0.6, 0.1, 0.3] if "Train implementing staff" in premise else [0.0, 1.0, 0.0]
    monkeypatch.setattr(nli, "finetuned_scorer", lambda: FakeScorer(about_the_task))
    verdict = check_verdict(hybrid.verify(claim("x", claim_type, "Not started"), TABLES, tau=0.5))
    assert verdict["label"] == "consistent" and verdict["evidence"]["ref"] == "T2:status"


def test_a_status_claim_with_no_record_in_either_table():
    ranked, why = hybrid.status_scored(claim("x", "action_status", "Completed", project="P000002"), TABLES,
                                       FakeScorer(lambda p, h: [1.0, 0.0, 0.0]))
    assert ranked == [] and "no task table" in why and "no report" not in why
    assert check_verdict(hybrid.choose_and_compare(claim("x", "action_status", "Completed"), ranked, why, 0.5))["label"] \
        == "not_enough_evidence"


def test_the_team_function_is_the_hybrid_and_stops_without_weights(tmp_path, monkeypatch):
    from nlp import api
    monkeypatch.setattr(nli, "finetuned_dir", lambda: tmp_path / "absent")
    nli.finetuned_scorer.cache_clear()
    with pytest.raises(SystemExit, match="not at"):
        api.verify(claim("بلغت نسبة الصرف 61%.", "pct", 61.0))       # even a type the model is not asked about
    nli.finetuned_scorer.cache_clear()
    monkeypatch.setattr(nli, "finetuned_scorer", lambda: FakeScorer(lambda p, h: [0.0, 1.0, 0.0]))
    monkeypatch.setattr(hybrid, "default_tables", lambda: TABLES)
    assert check_verdict(api.verify(claim("بلغت نسبة الصرف 61%.", "pct", 61.0)))["label"] == "consistent"


# ---------------------------------------------------------------- part 1c: the record decides the type

def about(name, probs=(0.7, 0.1, 0.2)):
    """A fake model that finds only premises naming `name` (an item or task) relevant."""
    return lambda premise, hypothesis: list(probs) if name in premise else [0.0, 1.0, 0.0]


def run(monkeypatch, fn, c, tau=0.5):
    monkeypatch.setattr(nli, "finetuned_scorer", lambda: FakeScorer(fn))
    return check_verdict(hybrid.verify(c, TABLES, tau=tau))


def test_a_none_claim_about_an_indicator_is_read_as_one(monkeypatch):
    fn = about("Schools rehabilitated\" is 12")                     # the current value, not the target
    v = run(monkeypatch, fn, claim("أُعيد تأهيل ١٢ مدرسة حتى الآن.", "none"))
    assert v["label"] == "consistent" and v["evidence"]["ref"] == "D2|indicator|Schools rehabilitated|current"
    assert "typed none" in v["reason"] and "indicator record" in v["reason"]
    assert run(monkeypatch, fn, claim("أُعيد تأهيل ١٥ مدرسة حتى الآن.", "none"))["label"] == "contradicting"


def test_the_value_is_read_from_the_sentence_not_taken_from_the_extractor(monkeypatch):
    fn = about("Train implementing staff\" is Not started")
    v = run(monkeypatch, fn, claim("مهمة تدريب الكوادر المنفذة لم يشرع فيها بعد.", "indicator", 999.0))
    assert v["label"] == "consistent" and v["evidence"]["ref"] == "T2:status"
    v = run(monkeypatch, fn, claim("مهمة تدريب الكوادر المنفذة أُنجزت.", "action_owner", "Someone"))
    assert v["label"] == "contradicting"


def test_a_date_for_a_task_finish_and_an_owner_for_an_action(monkeypatch):
    fn = about("Prepare bidding documents\" is planned")
    assert run(monkeypatch, fn, claim("ينتهي إعداد وثائق المناقصة في 15/09/2030.", "none"))["label"] == "consistent"
    assert run(monkeypatch, fn, claim("ينتهي إعداد وثائق المناقصة في 15/10/2030.", "none"))["label"] == "contradicting"
    fn = about("is the responsibility of")
    assert run(monkeypatch, fn, claim("تتولى Ministry of Finance نشر الخطط.", "none"))["label"] == "consistent"
    # another owner, or an acronym, is no owner the code can read without guessing: never contradicting
    assert run(monkeypatch, fn, claim("تتولى Ministry of Health نشر الخطط.", "none"))["label"] == "not_enough_evidence"
    assert run(monkeypatch, fn, claim("تتولى PMU نشر الخطط.", "none"))["label"] == "not_enough_evidence"


def test_nothing_read_from_the_sentence_is_not_enough_evidence(monkeypatch):
    fn = about("is the responsibility of")
    v = run(monkeypatch, fn, claim("تتولى الوزارة نشر الخطط.", "none"))           # no owner name the record can match
    assert v["label"] == "not_enough_evidence" and v["evidence"]["ref"].endswith("|responsibility")
    v = run(monkeypatch, about("Schools rehabilitated"), claim("تحسن أداء المدارس.", "none"))
    assert v["label"] == "not_enough_evidence"


def test_no_record_reaching_tau_stays_not_enough_evidence(monkeypatch):
    v = run(monkeypatch, lambda p, h: [0.2, 0.7, 0.1], claim("عُقدت ورشة عمل للشركاء.", "none"))
    assert v["label"] == "not_enough_evidence" and v["evidence"] is None and "1 - P(neutral) = 0.30" in v["reason"]
    v = run(monkeypatch, lambda p, h: [1.0, 0.0, 0.0], claim("عُقدت ورشة عمل.", "none", project="P000003"))
    assert v["label"] == "not_enough_evidence"                                    # the project has no records at all


def test_the_own_kind_reaching_tau_is_used_as_before(monkeypatch):
    def fn(premise, hypothesis):      # both the indicator and a task reach tau; the indicator is the claim's own kind
        return [0.9, 0.05, 0.05] if "Schools rehabilitated\" is 40" in premise else \
            [0.95, 0.0, 0.05] if "Train implementing staff" in premise else [0.0, 1.0, 0.0]
    v = run(monkeypatch, fn, claim("المستهدف ٤٠ مدرسة.", "indicator", 40.0))
    assert v["label"] == "consistent" and v["evidence"]["ref"] == "D2|indicator|Schools rehabilitated|target"
    assert "typed" not in v["reason"]


def test_types_outside_the_item_tables_never_search_them(monkeypatch):
    def boom():
        raise AssertionError("the model must not be called")
    monkeypatch.setattr(nli, "finetuned_scorer", boom)
    assert hybrid.verify(claim("بلغت نسبة الصرف 50%.", "pct", 50.0), TABLES)["label"] == "contradicting"
    assert hybrid.verify(claim("عُقدت ورشة.", "none", project=None), TABLES)["label"] == "not_enough_evidence"
