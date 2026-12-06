"""hybrid (SPEC step 4): the fine-tuned NLI model decides which record the claim is about; the rules compare the value.

Same signature as nlp.api.verify, with the evidence tables as an optional parameter.

- disbursed, pct, closing, closing_original have one candidate record, so the model has nothing to choose: the
  rules verifier answers as it is (nlp.verify.rules.verify).
- rating, indicator, action_status, action_owner, task_finish, task_status: every candidate record of
  nlp.verify.nli.candidates is paired with the claim; the one with the highest 1 - P(neutral) is the record the
  claim is about, if it reaches verification.nli.tau_about_hybrid (chosen on part A of dev_hard only). That
  choice settles the item, the rating kind, and target or current. rules.agrees then compares the claim's value
  with that record. Below the threshold, or no value: not_enough_evidence.
- task_status and action_status (step 4b): a sentence alone often cannot say whether an activity is a portfolio task or
  an action-plan item, so a status claim is paired with the status records of both tables (the project's tasks and its
  latest report's action plan), and the record chosen decides, whichever table it is in.
"""
from nlp.verify import nli, rules
from nlp.verify.rules import Tables, default_tables

SINGLE_RECORD = frozenset(rules.REPORT_FIELDS)
STATUS_TYPES = ("task_status", "action_status")


def verify(claim: dict, tables: Tables | None = None, tau: float | None = None) -> dict:
    tables = tables or default_tables()
    if claim["type"] in SINGLE_RECORD or claim["type"] == "none" or not claim.get("project"):
        return rules.verify(claim, tables)
    if claim.get("value") is None:
        return rules.verdict("not_enough_evidence", "No value could be read from the claim.")
    scorer = nli.finetuned_scorer()
    tau = nli.threshold("tau_about_hybrid") if tau is None else tau
    ranked, why = status_scored(claim, tables, scorer) if claim["type"] in STATUS_TYPES else nli.scored(claim, tables, scorer)
    return choose_and_compare(claim, ranked, why, tau)


def status_scored(claim: dict, tables: Tables, scorer) -> tuple[list, str]:
    """nli.scored for a status claim, over the status records of both tables: tasks, then action-plan items."""
    found, whys = [], []
    for claim_type in STATUS_TYPES:
        candidates, why = nli.candidates({**claim, "type": claim_type}, tables)
        found += candidates
        if why:
            whys.append(why)
    if not found:
        return [], f"No record to check against: {'; '.join(whys)}."
    probs = scorer.scores([(c.premise, claim["claim"]) for c in found])
    return sorted(zip(found, probs, strict=True), key=lambda cp: -nli.about(cp[1])), ""


def choose_and_compare(claim: dict, ranked: list, why: str, tau: float) -> dict:
    if not ranked:
        return rules.verdict("not_enough_evidence", why)
    best, p = ranked[0]
    ev = best.evidence
    if nli.about(p) < tau:
        return rules.verdict("not_enough_evidence",
                             f"No record speaks to the claim (best: {ev['ref']}, 1 - P(neutral) = {nli.about(p):.2f}).")
    result = rules.agrees(claim["type"], claim, ev["value"])
    if result is None:
        return rules.verdict("not_enough_evidence", f"The record {ev['ref']} holds no comparable value.", ev)
    if result:
        return rules.verdict("consistent", f"The claim matches {ev['file']} ({ev['ref']}): {ev['value']}.", ev)
    return rules.verdict("contradicting",
                         f"The claim states {claim['value']}, but {ev['file']} ({ev['ref']}) holds {ev['value']}.", ev)
