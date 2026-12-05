"""Metric definitions, checked on examples worked out by hand."""
import pytest

from nlp.evalkit import metrics as M
from nlp.evalkit import run as R


def gold(claim_id, text, claim_type, value, label="consistent", project="P1", report="r.txt"):
    return {"claim_id": claim_id, "report_file": report, "project_id": project, "claim_text_ar": text,
            "claim_type": claim_type, "claimed_value": value, "label": label}


def claim(text, claim_type, value, project="P1"):
    return {"claim": text, "project": project, "type": claim_type, "value": value, "date": None}


def test_span_and_locate():
    assert M.span_iou(0, 10, 0, 10) == 1.0 and M.span_iou(0, 10, 10, 20) == 0.0
    assert M.span_iou(0, 10, 5, 15) == pytest.approx(5 / 15)
    assert M.locate("bbb", "aaa bbb ccc") == (4, 7) and M.locate("zzz", "aaa bbb") is None


def test_one_prediction_matches_one_gold():
    assert M.match([(0, 10), (0, 10), None], [(0, 10)]) == [(0, 0)]
    assert M.match([(0, 4)], [(0, 10)]) == []                     # overlap 0.4 is below the threshold


def test_extraction_scores_by_hand():
    pairs = [(claim("a", "pct", 45.0), gold("c1", "a", "pct", "45")),                    # all right
             (claim("b", "disbursed", 60.0), gold("c2", "b", "pct", "60")),              # wrong type, so value is wrong too
             (claim("c", "closing", "2027-02-28", project=None), gold("c3", "c", "closing", "2027-02-28"))]   # project missing
    s = M.extraction_scores(pairs, n_predicted=4, n_gold=5)
    assert (s["matched"], s["spurious"], s["missed"]) == (3, 1, 2)
    assert s["detection"] == {"precision": 0.75, "recall": 0.6, "f1": 0.6667}
    assert s["field_accuracy"] == {"type": 0.6667, "value": 0.6667, "project": 0.6667}
    assert s["field_end_to_end"] == {"type": 0.4, "value": 0.4, "project": 0.4}
    assert s["all_fields_correct"] == {"matched": 0.3333, "end_to_end": 0.2}


def test_nothing_extracted():
    s = M.extraction_scores([], n_predicted=0, n_gold=5)
    assert s["detection"] == {"precision": None, "recall": 0.0, "f1": 0.0} and s["field_end_to_end"]["type"] == 0.0


def test_verification_scores_by_hand():
    g = ["consistent"] * 4 + ["contradicting"] * 4 + ["not_enough_evidence"] * 2
    p = ["consistent", "consistent", "consistent", "contradicting",                 # 3 of 4
         "contradicting", "contradicting", "consistent", "missed",                  # 2 of 4, one never extracted
         "not_enough_evidence", "consistent"]                                       # 1 of 2
    s = M.verification_scores(p, g)
    assert s["accuracy"] == 0.6 and s["recall_contradicting"] == 0.5
    # consistent: P 3/5, R 3/4, F1 2/3.  contradicting: P 2/3, R 2/4, F1 4/7.  not enough: P 1/1, R 1/2, F1 2/3.
    assert s["per_label"]["consistent"] == {"precision": 0.6, "recall": 0.75, "f1": 0.6667, "support": 4}
    assert s["per_label"]["contradicting"]["f1"] == pytest.approx(4 / 7, abs=1e-4)
    assert s["macro_f1"] == pytest.approx((2 / 3 + 4 / 7 + 2 / 3) / 3, abs=1e-4)
    assert s["confusion_gold_then_predicted"]["contradicting -> missed"] == 1


def test_always_one_label_is_not_rewarded():
    g = ["consistent"] * 4 + ["contradicting"] * 4 + ["not_enough_evidence"] * 2
    s = M.verification_scores(["consistent"] * 10, g)
    assert s["accuracy"] == 0.4 and s["recall_contradicting"] == 0.0
    assert s["macro_f1"] == pytest.approx((2 * 0.4 * 1 / 1.4) / 3, abs=1e-4)


def test_runner_end_to_end_on_a_made_up_set(tmp_path):
    text = "الصرف بلغ 45 بالمئة. عُقد اجتماعان للجنة. تاريخ الإغلاق 2027-02-28."
    (tmp_path / "r.txt").write_text(text, encoding="utf-8")
    rows = [gold("c1", "الصرف بلغ 45 بالمئة", "pct", "45", "consistent"),
            gold("c2", "عُقد اجتماعان للجنة", "none", "", "not_enough_evidence"),
            gold("c3", "تاريخ الإغلاق 2027-02-28", "closing", "2027-02-28", "contradicting")]

    def extractor(report_text):                       # finds two of three; one value wrong
        return [claim("الصرف بلغ 45 بالمئة", "pct", 54.0), claim("عُقد اجتماعان للجنة", "none", None)]

    def verifier(c):
        label = "not_enough_evidence" if c["type"] == "none" else "consistent"
        return {"label": label, "evidence": None, "reason": "test"}

    scores, details, matched = R.run_extraction(extractor, rows, tmp_path)
    assert (scores["matched"], scores["missed"], scores["spurious"]) == (2, 1, 0)
    assert scores["field_accuracy"]["type"] == 1.0 and scores["field_accuracy"]["value"] == 0.5
    assert details[0]["missed"] == ["c3"] and set(matched) == {"c1", "c2"}

    alone, _ = R.run_verification(verifier, rows, {r["claim_id"]: R.gold_claim(r) for r in rows})
    assert alone["accuracy"] == 0.6667 and alone["recall_contradicting"] == 0.0
    end_to_end, rows_out = R.run_verification(verifier, rows, matched)
    assert [d["predicted"] for d in rows_out] == ["consistent", "not_enough_evidence", "missed"]
    assert end_to_end["correct_by_claim_type"] == {"closing": "0/1", "none": "1/1", "pct": "1/1"}


def test_a_sentence_not_in_the_text_is_counted(tmp_path):
    (tmp_path / "r.txt").write_text("نص التقرير هنا.", encoding="utf-8")
    rows = [gold("c1", "نص التقرير هنا", "none", "", "not_enough_evidence")]
    scores, _, _ = R.run_extraction(lambda t: [claim("جملة ليست في النص", "none", None)], rows, tmp_path)
    assert scores["predicted_not_in_text"] == 1 and scores["matched"] == 0 and scores["spurious"] == 1
