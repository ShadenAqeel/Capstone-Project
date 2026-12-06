"""rules-tfidf: the verification baseline (SPEC step 3). Same signature as nlp.api.verify, with the evidence
tables as an optional parameter.

1. Find the evidence. The claim's project and type select the table and field:
   disbursed, pct, closing, closing_original, rating  -> the project's latest report in reports.csv
   indicator, action_status, action_owner             -> that report's rows in facts.csv
   task_finish, task_status                           -> the project's tasks in the portfolio tables
   When several rows qualify (indicators, action items, tasks) the claim must name the item: a «quoted name» is
   matched by TF-IDF over character n-grams and must reach verification.min_item_similarity; without a quoted
   name the item's own name must appear whole in the sentence. Otherwise no row qualifies. A rating claim must
   use the words of exactly one rating kind, an indicator claim those of the target or the current value
   (nlp/config/verification.yaml).
2. Compare. A number is consistent when it equals the record rounded to the precision the claim writes
   (45 against 45.27 is consistent, 60 is not; "12 ألف" is written to the thousand, so 12345 is consistent with it).
   Dates must be equal. Ratings, statuses and owners are compared
   in the record's English form, Arabic wordings mapped through nlp/config/terms.yaml.
3. No record of that kind for that project, no project, no readable value, or a claim of type none:
   not_enough_evidence. Missing evidence is never contradicting.
"""
import math
from collections import defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp import data
from nlp.extract.common import QUOTED, find_term, search_form, without_quotes
from nlp.schema import CLAIM_TYPES
from nlp.settings import config_path, load_yaml, settings
from nlp.textnorm import counts_written, numbers_written

REPORT_FIELDS = {"disbursed": "disbursed_m", "pct": "pct_disbursed", "closing": "rev_closing",
                 "closing_original": "orig_closing"}
TASK_FIELDS = {"task_finish": "planned_finish", "task_status": "status"}
ACTION_FIELDS = {"action_status": "status", "action_owner": "responsibility"}


@dataclass
class Tables:
    """The evidence: rows of reports.csv, facts.csv and the portfolio tables, indexed for lookup."""
    latest_report: dict[str, dict]                  # project -> its latest reports.csv row
    facts_by_doc: dict[str, list[dict]]             # doc_id -> facts.csv rows
    tasks_by_project: dict[str, list[tuple[str, dict]]]   # project -> [(file name, task row)]

    @classmethod
    def from_rows(cls, reports: list[dict], facts: list[dict], portfolios: dict[str, list[dict]]) -> "Tables":
        choice = settings()["verification"]["evidence_report"]
        if choice != "latest":   # open question 1: only the latest report is implemented
            raise ValueError(f"verification.evidence_report: {choice!r} is not implemented, only 'latest'")
        latest: dict[str, dict] = {}
        for r in reports:
            key = (r["report_date"], float(r.get("seq_no") or 0), r["doc_id"])
            best = latest.get(r["project_id"])
            if best is None or key > (best["report_date"], float(best.get("seq_no") or 0), best["doc_id"]):
                latest[r["project_id"]] = r
        docs = {r["doc_id"] for r in latest.values()}
        by_doc: dict[str, list[dict]] = defaultdict(list)
        for f in facts:
            if f["doc_id"] in docs:
                by_doc[f["doc_id"]].append(f)
        tasks: dict[str, list[tuple[str, dict]]] = defaultdict(list)
        for name, rows in portfolios.items():
            for row in rows:
                tasks[row["project_id"]].append((name, row))
        return cls(latest, dict(by_doc), dict(tasks))


@lru_cache(maxsize=2)
def default_tables(folder: Path | None = None) -> Tables:
    """Evidence for lookup only. These tables hold held-out task rows (data/demo_portfolio.csv): never build
    training or development examples from them."""
    folder = folder or data.data_dir()
    portfolios = {}
    for relative in rules()["portfolio_files"]:
        path = data.REPO_ROOT / relative if not relative.startswith("data/") else folder / relative[len("data/"):]
        if path.exists():
            portfolios[path.name] = data.read_csv(path)
    return Tables.from_rows(data.read_csv(folder / "reports.csv"), data.read_csv(folder / "facts.csv"), portfolios)


@lru_cache(maxsize=1)
def rules() -> dict:
    return load_yaml(config_path(settings()["verification"]["rules_file"]))


# ---------------------------------------------------------------- choosing a row

def best_match(query: str, candidates: list[str]) -> tuple[int, float] | None:
    """Index and cosine of the candidate closest to the query (character 3-5-grams), or None when every cosine
    is 0."""
    if not candidates:
        return None
    texts = [search_form(query)] + [search_form(c) for c in candidates]
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
    scores = cosine_similarity(matrix[0], matrix[1:])[0]
    best = int(scores.argmax())
    if scores[best] <= 0:
        return None
    return best, float(scores[best])


def match_item(sentence: str, names: list[list[str]]) -> int | None:
    """Index of the item the claim names, or None. names[i] lists item i's names (e.g. English and Arabic).

    A «quoted name» in the sentence is compared with every name by TF-IDF; the best must reach
    verification.min_item_similarity. Without a quoted name, an item qualifies only when one of its names appears
    whole in the sentence (the longest such name wins)."""
    quoted = [q[1:-1] for q in QUOTED.findall(sentence)]
    flat = [(i, n) for i, item in enumerate(names) for n in item if n and n.strip()]
    if not flat:
        return None
    if quoted:
        found = best_match(" ".join(quoted), [n for _, n in flat])
        if found is None or found[1] < settings()["verification"]["min_item_similarity"]:
            return None
        return flat[found[0]][0]
    text = search_form(sentence)
    whole = [(len(n), i) for i, n in flat if search_form(n) in text]
    return max(whole)[1] if whole else None


# ---------------------------------------------------------------- comparing

def written_decimals(claim: dict) -> int:
    """How many decimals the claim writes for its value: from the sentence when the number is there, else from the value.
    A count with a scale word is written to that scale: "12 الف" gives -3 (thousands), "2.5 مليون" gives -5."""
    value = float(claim["value"])
    for text, scale in counts_written(without_quotes(claim["claim"])):
        if round(float(text) * scale, 6) == value:
            return (len(text.split(".")[1]) if "." in text else 0) - round(math.log10(scale))
    for text in numbers_written(without_quotes(claim["claim"])):
        if float(text) == value:
            return len(text.split(".")[1]) if "." in text else 0
    text = repr(value)
    return 0 if text.endswith(".0") else len(text.split(".")[1])


def number_agrees(claim: dict, record: str) -> bool | None:
    try:
        exact = Decimal(record.replace(",", "").strip())
    except InvalidOperation:
        return None
    places = written_decimals(claim)
    rounded = exact.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return rounded == Decimal(str(float(claim["value"]))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def canonical(kind: str, value: str) -> str:
    """A rating or status in the record's English form, casefolded; Arabic wording mapped through terms.yaml."""
    mapped = find_term(kind, value) if kind else None
    return " ".join((mapped or value).split()).casefold()


def agrees(claim_type: str, claim: dict, record: str) -> bool | None:
    """True, False, or None when the record holds no comparable value."""
    if not str(record).strip():
        return None
    kind = CLAIM_TYPES[claim_type]
    if kind == "number":
        return number_agrees(claim, record)
    if kind == "date":
        return str(claim["value"]).strip() == record.strip()
    term_kind = "rating" if claim_type == "rating" else "status" if claim_type in ("action_status", "task_status") else None
    return canonical(term_kind, str(claim["value"])) == canonical(term_kind, record)


# ---------------------------------------------------------------- the verdict

def verdict(label: str, reason: str, evidence: dict | None = None) -> dict:
    return {"label": label, "evidence": evidence, "reason": reason}


def find_evidence(claim: dict, tables: Tables) -> tuple[dict | None, str]:
    """({file, ref, value}, '') or (None, why there is none)."""
    project, claim_type, sentence = claim["project"], claim["type"], claim["claim"]
    if claim_type in TASK_FIELDS:
        tasks = tables.tasks_by_project.get(project, [])
        if not tasks:
            return None, f"no task table for project {project}"
        found = match_item(sentence, [[t["task_name"], t.get("task_name_ar", "")] for _, t in tasks])
        if found is None:
            return None, "no task of the project matches the claim"
        name, task = tasks[found]
        column = TASK_FIELDS[claim_type]
        return {"file": name, "ref": f"{task['task_id']}:{column}", "value": task[column]}, ""

    report = tables.latest_report.get(project)
    if report is None:
        return None, f"no report of project {project} in reports.csv"
    doc = report["doc_id"]
    if claim_type in REPORT_FIELDS:
        column = REPORT_FIELDS[claim_type]
        return {"file": "reports.csv", "ref": f"{doc}:{column}", "value": report[column]}, ""
    if claim_type == "rating":
        text = search_form(without_quotes(sentence))
        named = [kind for kind, words in rules()["rating_kinds"].items()
                 if any(search_form(w) in text for w in words)]
        if len(named) != 1:
            return None, "the claim does not say which rating it is about"
        column = named[0]
        return {"file": "reports.csv", "ref": f"{doc}:{column}", "value": report[column]}, ""

    facts = tables.facts_by_doc.get(doc, [])
    if claim_type == "indicator":
        text = search_form(without_quotes(sentence))
        said = [f for f in ("target", "current") if any(search_form(w) in text for w in rules()[f"{f}_words"])]
        if len(said) != 1:
            return None, "the claim does not say whether it gives the target or the current value"
        field = said[0]
        rows = [f for f in facts if f["section"] == "indicator" and f["field"] == field]
    else:
        field = ACTION_FIELDS[claim_type]
        rows = [f for f in facts if f["section"] == "action_plan" and f["field"] == field]
    if not rows:
        return None, f"the latest report of {project} has no {'indicator' if claim_type == 'indicator' else 'action plan'} rows"
    found = match_item(sentence, [[f["item"]] for f in rows])
    if found is None:
        return None, "no item of the latest report matches the claim"
    row = rows[found]
    return {"file": "facts.csv", "ref": f"{doc}|{row['section']}|{row['item']}|{row['field']}", "value": row["value"]}, ""


def verify(claim: dict, tables: Tables | None = None) -> dict:
    claim_type = claim["type"]
    if claim_type == "none":
        return verdict("not_enough_evidence", "The statement is not of a kind the records hold.")
    if not claim.get("project"):
        return verdict("not_enough_evidence", "The claim does not name a project, so no record can be chosen.")
    if claim.get("value") is None:
        return verdict("not_enough_evidence", "No value could be read from the claim.")
    evidence, why = find_evidence(claim, tables or default_tables())
    if evidence is None:
        return verdict("not_enough_evidence", f"No record to check against: {why}.")
    result = agrees(claim_type, claim, evidence["value"])
    if result is None:
        return verdict("not_enough_evidence", f"The record {evidence['ref']} holds no comparable value.", evidence)
    if result:
        return verdict("consistent", f"The claim matches {evidence['file']} ({evidence['ref']}): {evidence['value']}.", evidence)
    reason = f"The claim states {claim['value']}, but {evidence['file']} ({evidence['ref']}) holds {evidence['value']}."
    if claim_type == "closing":
        report = (tables or default_tables()).latest_report.get(claim["project"], {})
        if report.get("orig_closing") == str(claim["value"]) and report.get("orig_closing") != evidence["value"]:
            reason += " The claim gives the original closing date; the closing date was extended."
    return verdict("contradicting", reason, evidence)
