"""The closed vocabularies and the two objects Member 2 exchanges with the team.

Team interface (project plan, section 7):
    extract_claims(text) -> [{claim, project, type, value, date}]
    verify(claim)        -> {label, evidence, reason}

The claim types and labels below are the ones used in data/test_claims.csv (Member 1's schema),
so extraction can be scored field by field against it.
"""
import re
from datetime import date

LABELS = ("consistent", "contradicting", "not_enough_evidence")

# type -> how its value is written
CLAIM_TYPES = {
    "disbursed": "number",         # amount disbursed, in millions of the loan currency
    "pct": "number",               # share disbursed, in percent
    "closing": "date",             # closing date in force (revised if extended)
    "closing_original": "date",    # original closing date
    "rating": "text",              # a PDO / IP / risk rating
    "action_status": "text",       # status of an action-plan item
    "action_owner": "text",        # who is responsible for an action-plan item
    "indicator": "number",         # value of a results indicator
    "task_finish": "date",         # planned finish of a portfolio task
    "task_status": "text",         # status of a portfolio task
    "none": "empty",               # a statement with nothing in the records to check
}

CLAIM_KEYS = ("claim", "project", "type", "value", "date")
VERDICT_KEYS = ("label", "evidence", "reason")
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


def normalize_value(claim_type: str, value):
    """The comparable form of a value: float for numbers, ISO string for dates, casefolded text, None for empty."""
    kind = CLAIM_TYPES[claim_type]
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if kind == "empty":
        return None
    if kind == "number":
        return float(str(value).replace(",", "").replace("%", "").strip())
    if kind == "date":
        text = value.isoformat() if isinstance(value, date) else str(value).strip()
        if not _ISO.fullmatch(text):
            raise ValueError(f"{claim_type} needs an ISO date (YYYY-MM-DD), got {value!r}")
        date.fromisoformat(text)
        return text
    return " ".join(str(value).split()).casefold()


def values_equal(claim_type: str, a, b, tolerance: float = 1e-9) -> bool:
    """Exact match after normalization (numbers within a tiny float tolerance)."""
    x, y = normalize_value(claim_type, a), normalize_value(claim_type, b)
    if isinstance(x, float) and isinstance(y, float):
        return abs(x - y) <= tolerance
    return x == y


def check_claim(claim: dict) -> dict:
    """Raise ValueError unless the dict is a valid claim of the team interface. Returns it unchanged."""
    if set(claim) != set(CLAIM_KEYS):
        raise ValueError(f"a claim has exactly the keys {CLAIM_KEYS}, got {sorted(claim)}")
    if not isinstance(claim["claim"], str) or not claim["claim"].strip():
        raise ValueError("claim['claim'] is the sentence as it appears in the text")
    if claim["type"] not in CLAIM_TYPES:
        raise ValueError(f"unknown claim type {claim['type']!r}")
    normalize_value(claim["type"], claim["value"])
    if claim["type"] == "none" and claim["value"] is not None:
        raise ValueError("a claim of type 'none' has no value")
    if claim["date"] is not None and not _ISO.fullmatch(str(claim["date"])):
        raise ValueError("claim['date'] is an ISO date or None")
    return claim


def check_verdict(verdict: dict) -> dict:
    """Raise ValueError unless the dict is a valid verdict of the team interface. Returns it unchanged."""
    if set(verdict) != set(VERDICT_KEYS):
        raise ValueError(f"a verdict has exactly the keys {VERDICT_KEYS}, got {sorted(verdict)}")
    if verdict["label"] not in LABELS:
        raise ValueError(f"unknown label {verdict['label']!r}")
    if not isinstance(verdict["reason"], str):
        raise ValueError("verdict['reason'] is a sentence")
    return verdict
