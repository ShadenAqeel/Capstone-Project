"""The team interface objects and how values are compared."""
import pytest

from nlp import api
from nlp.schema import CLAIM_TYPES, LABELS, check_claim, check_verdict, normalize_value, values_equal


def test_vocabularies():
    assert LABELS == ("consistent", "contradicting", "not_enough_evidence")
    assert set(CLAIM_TYPES) == {"disbursed", "pct", "closing", "closing_original", "rating", "action_status",
                                "action_owner", "indicator", "task_finish", "task_status", "none"}


def test_values_are_compared_in_one_form():
    assert values_equal("pct", "45", 45.0) and values_equal("disbursed", "1,250.5", 1250.5)
    assert not values_equal("pct", 45, 45.27)                    # exact match: rounding is the verifier's business
    assert values_equal("rating", "Moderately  Satisfactory", "moderately satisfactory")
    assert values_equal("closing", "2027-02-28", "2027-02-28") and not values_equal("closing", "2027-02-28", "2027-03-01")
    assert normalize_value("none", "") is None and values_equal("none", None, "")
    with pytest.raises(ValueError):
        normalize_value("closing", "28/02/2027")


def test_claim_and_verdict_shape():
    ok = {"claim": "x", "project": "P1", "type": "pct", "value": 45, "date": None}
    assert check_claim(ok) is ok
    for bad in ({**ok, "type": "amount"}, {**ok, "confidence": 1}, {k: v for k, v in ok.items() if k != "date"},
                {**ok, "claim": " "}, {**ok, "type": "none"}, {**ok, "date": "Sep 2024"}):
        with pytest.raises(ValueError):
            check_claim(bad)
    verdict = {"label": "contradicting", "evidence": {"file": "facts.csv", "ref": "row", "value": "45.27"}, "reason": "r"}
    assert check_verdict(verdict) is verdict
    with pytest.raises(ValueError):
        check_verdict({**verdict, "label": "wrong"})


def test_api_takes_what_the_plan_says():
    import inspect
    assert list(inspect.signature(api.extract_claims).parameters) == ["text"]
    assert list(inspect.signature(api.verify).parameters) == ["claim"]
