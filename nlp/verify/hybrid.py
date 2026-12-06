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
- The record decides the type (part 1c). A claim typed none, task_*, action_* or indicator whose own kind has no record
  reaching tau (a none claim has no own kind) is scored against the project's other item tables: indicator rows
  (current and target), tasks (finish, status) and action-plan rows (status, owner). If the best of those reaches tau,
  its kind and field decide what is compared, and the value is read again from the sentence for that kind by the
  shared extraction parsers (nlp.extract.common.parse_value), never the extractor's value. An owner record is
  consistent only when the sentence names that owner; otherwise not_enough_evidence, never contradicting (reading an
  owner from free text would be a guess). Nothing read: not_enough_evidence. tau, the model and the comparison rules are unchanged.
"""
from nlp.extract.common import parse_value, search_form
from nlp.verify import nli, rules
from nlp.verify.rules import Tables, default_tables

SINGLE_RECORD = frozenset(rules.REPORT_FIELDS)
STATUS_TYPES = ("task_status", "action_status")
ITEM_KINDS = ("indicator", "task_finish", "task_status", "action_status", "action_owner")


def verify(claim: dict, tables: Tables | None = None, tau: float | None = None) -> dict:
    tables = tables or default_tables()
    if claim["type"] in SINGLE_RECORD or not claim.get("project"):
        return rules.verify(claim, tables)
    scorer = nli.finetuned_scorer()
    tau = nli.threshold("tau_about_hybrid") if tau is None else tau
    if claim["type"] == "rating":
        if claim.get("value") is None:
            return rules.verdict("not_enough_evidence", "No value could be read from the claim.")
        ranked, why = nli.scored(claim, tables, scorer)
        return choose_and_compare(claim, ranked, why, tau)
    own = own_kinds(claim["type"])
    ranked, why = (status_scored(claim, tables, scorer) if claim["type"] in STATUS_TYPES
                   else nli.scored(claim, tables, scorer) if own else ([], ""))
    if ranked and nli.about(ranked[0][1]) >= tau:
        if claim.get("value") is None:
            return rules.verdict("not_enough_evidence", "No value could be read from the claim.")
        return choose_and_compare(claim, ranked, why, tau)
    return other_kinds(claim, tables, scorer, tau, ranked, why)


def own_kinds(claim_type: str) -> tuple[str, ...]:
    if claim_type == "none":
        return ()
    return STATUS_TYPES if claim_type in STATUS_TYPES else (claim_type,)


def sentence_value(kind: str, sentence: str):
    """The value a sentence states for a record of this kind (not an owner), read by the extraction parsers; None when
    it states none."""
    return parse_value(kind, None, sentence)


def other_kinds(claim: dict, tables: Tables, scorer, tau: float, own_ranked: list, own_why: str) -> dict:
    """Part 1c: the claim's own kind has no record reaching tau; the project's other item tables are searched."""
    found = []
    for kind in ITEM_KINDS:
        if kind not in own_kinds(claim["type"]):
            found += [(kind, c) for c in nli.candidates({**claim, "type": kind}, tables)[0]]
    probs = scorer.scores([(c.premise, claim["claim"]) for _, c in found]) if found else []
    ranked = sorted(zip(found, probs, strict=True), key=lambda kp: -nli.about(kp[1]))
    if not ranked or nli.about(ranked[0][1]) < tau:
        if claim["type"] == "none" and not ranked:
            return rules.verdict("not_enough_evidence", "The statement is not of a kind the records hold.")
        best = max([(nli.about(p), c.evidence["ref"]) for c, p in own_ranked] +
                   [(nli.about(p), c.evidence["ref"]) for (_, c), p in ranked], default=None)
        if best is None:
            return rules.verdict("not_enough_evidence", own_why or "No record to check against.")
        return rules.verdict("not_enough_evidence",
                             f"No record speaks to the claim (best: {best[1]}, 1 - P(neutral) = {best[0]:.2f}).")
    (kind, best), _ = ranked[0]
    ev = best.evidence
    typed = f"The claim was typed {claim['type']}; the closest record, {ev['ref']}, is a {kind} record"
    if kind == "action_owner":     # an owner cannot be read from free text without guessing (a Latin acronym is no
        named = search_form(ev["value"]) in search_form(claim["claim"])   # owner): only the record's own name counts
        if not named:
            return rules.verdict("not_enough_evidence", f"{typed}, and the sentence does not name its owner.", ev)
        return rules.verdict("consistent", f"{typed}: the sentence names {ev['value']}, as {ev['file']} holds.", ev)
    value = sentence_value(kind, claim["claim"])
    if value is None:
        return rules.verdict("not_enough_evidence", f"{typed}, and the sentence states no {kind} value.", ev)
    result = rules.agrees(kind, {**claim, "type": kind, "value": value}, ev["value"])
    if result is None:
        return rules.verdict("not_enough_evidence", f"{typed}, and it holds no comparable value.", ev)
    if result:
        return rules.verdict("consistent", f"{typed}: the sentence states {value}, as {ev['file']} holds ({ev['value']}).", ev)
    return rules.verdict("contradicting", f"{typed}: the sentence states {value}, but {ev['file']} holds {ev['value']}.", ev)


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
