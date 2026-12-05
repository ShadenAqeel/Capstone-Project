"""NLI verifiers (SPEC step 4): a multilingual NLI model reads the claim against each candidate record.

    verify_zero_shot(claim)   the pinned checkpoint as published (verification.nli.model, .revision)
    verify_finetuned(claim)   the same model trained on our claim-evidence pairs (nlp/verify/train_local.py,
                              or nlp/train_nli.ipynb in Colab; both run nlp/verify/nli_train.py)

Same signature as nlp.api.verify, with the evidence tables as an optional parameter.

1. Candidates. The claim's project and type select the records, as in the rules verifier: one field of the
   latest report (disbursed, pct, closing, closing_original), its three ratings (rating), every indicator row,
   current and target (indicator), every action row of that field (action_status, action_owner), every task of
   the project, that field (task_finish, task_status). Type none, no project, or no candidate:
   not_enough_evidence, without a model call.
2. Pairs. Premise: the record written as an English sentence (record_sentence). Hypothesis: the claim sentence
   exactly as written. Nothing else reaches the model: no parsed value, no rule.
3. One label. Each pair gives P(entailment), P(neutral), P(contradiction). The claim is about the candidate with
   the highest 1 - P(neutral). Below the threshold tau: not_enough_evidence. Otherwise consistent when
   P(entailment) >= P(contradiction) for that candidate, else contradicting; that record is the evidence.
   tau is chosen on part A of dev_hard only (nlp/scripts/tune_threshold.py) and kept in settings.yaml.

The model always runs in fp32 (the checkpoint is stored in float16). Pair probabilities are cached under
nlp/cache/nli/, one file per model (name and revision, or a hash of the fine-tuned weights), so a second run reads
the cache and gives the same scores.
"""
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from nlp.settings import NLP_ROOT, config_path, settings
from nlp.verify import rules
from nlp.verify.rules import ACTION_FIELDS, REPORT_FIELDS, TASK_FIELDS, Tables, default_tables

CACHE_DIR = NLP_ROOT / "cache" / "nli"
PAIRS_FILE = NLP_ROOT / "verify" / "pairs.jsonl"
NLI_LABELS = ("entailment", "neutral", "contradiction")
RATING_NAMES = {"pdo_curr": "progress towards achieving the project development objective",
                "ip_curr": "overall implementation progress",
                "risk_curr": "overall risk"}
FIELD_NAMES = {"current": "current value", "target": "target value"}


def cfg() -> dict:
    return settings()["verification"]["nli"]


# ---------------------------------------------------------------- records as sentences

def english_date(iso: str) -> str:
    try:
        day = date.fromisoformat(iso.strip())
    except ValueError:
        return iso.strip()
    return f"{day.day} {day.strftime('%B')} {day.year}"


def plain_number(text: str) -> str:
    """45.270 -> 45.27, 20.00 -> 20, 1,200.5 -> 1200.5. Anything that is not a number is returned as it is."""
    try:
        number = Decimal(text.replace(",", "").strip())
    except InvalidOperation:
        return text.strip()
    shown = format(number.normalize(), "f")
    return shown[:-2] if shown.endswith(".0") else shown


def with_unit(value: str, unit: str) -> str:
    unit = (unit or "").strip()
    if unit == "date":
        return english_date(value)
    shown = plain_number(value)
    if unit in ("", "Number", "Text", "Yes/No"):
        return shown
    if unit == "Percentage":
        return f"{shown} percent"
    return f"{shown} ({unit})"


def record_sentence(claim_type: str, record: dict) -> str:
    """The record a candidate stands for, as one English sentence. `record` holds what the sentence needs:
    value, and per type currency, kind, item, field, unit or task."""
    v = record["value"]
    if claim_type == "disbursed":
        return f"The amount disbursed from the project's financing is {plain_number(v)} million {record['currency']}."
    if claim_type == "pct":
        return f"{plain_number(v)} percent of the project's financing has been disbursed."
    if claim_type == "closing":
        return f"The project's closing date currently in force is {english_date(v)}."
    if claim_type == "closing_original":
        return f"The project's original closing date was {english_date(v)}."
    if claim_type == "rating":
        return f"The rating of {RATING_NAMES[record['kind']]} is {v}."
    if claim_type == "indicator":
        return (f"The {FIELD_NAMES[record['field']]} of the indicator \"{record['item'].strip()}\" is "
                f"{with_unit(v, record.get('unit', ''))}.")
    if claim_type == "action_status":
        return f"The status of the action \"{record['item'].strip()}\" is {v}."
    if claim_type == "action_owner":
        return f"The action \"{record['item'].strip()}\" is the responsibility of {v}."
    if claim_type == "task_finish":
        return f"The task \"{record['task'].strip()}\" is planned to finish on {english_date(v)}."
    if claim_type == "task_status":
        return f"The status of the task \"{record['task'].strip()}\" is {v}."
    raise ValueError(claim_type)


# ---------------------------------------------------------------- candidates

@dataclass(frozen=True)
class Candidate:
    evidence: dict          # {file, ref, value}, as the rules verifier writes it
    premise: str


def candidates(claim: dict, tables: Tables) -> tuple[list[Candidate], str]:
    """(candidate records, '') or ([], why there is none)."""
    project, claim_type = claim["project"], claim["type"]
    if claim_type in TASK_FIELDS:
        column = TASK_FIELDS[claim_type]
        tasks = tables.tasks_by_project.get(project, [])
        out = [Candidate({"file": name, "ref": f"{t['task_id']}:{column}", "value": t[column]},
                         record_sentence(claim_type, {"value": t[column], "task": t["task_name"]}))
               for name, t in tasks if str(t.get(column, "")).strip()]
        return out, ("" if out else f"no task table for project {project}")

    report = tables.latest_report.get(project)
    if report is None:
        return [], f"no report of project {project} in reports.csv"
    doc = report["doc_id"]
    if claim_type in REPORT_FIELDS:
        column = REPORT_FIELDS[claim_type]
        if not str(report.get(column, "")).strip():
            return [], f"the latest report of {project} has no {column}"
        record = {"value": report[column], "currency": report.get("currency", "")}
        return [Candidate({"file": "reports.csv", "ref": f"{doc}:{column}", "value": report[column]},
                          record_sentence(claim_type, record))], ""
    if claim_type == "rating":
        out = [Candidate({"file": "reports.csv", "ref": f"{doc}:{kind}", "value": report[kind]},
                         record_sentence("rating", {"value": report[kind], "kind": kind}))
               for kind in RATING_NAMES if str(report.get(kind, "")).strip()]
        return out, ("" if out else f"the latest report of {project} has no rating")

    facts = tables.facts_by_doc.get(doc, [])
    if claim_type == "indicator":
        rows = [f for f in facts if f["section"] == "indicator" and f["field"] in FIELD_NAMES and f["value"].strip()]
    else:
        field = ACTION_FIELDS[claim_type]
        rows = [f for f in facts if f["section"] == "action_plan" and f["field"] == field and f["value"].strip()]
    out = [Candidate({"file": "facts.csv", "ref": f"{doc}|{f['section']}|{f['item']}|{f['field']}", "value": f["value"]},
                     record_sentence(claim_type, f)) for f in rows]
    what = "indicator" if claim_type == "indicator" else "action plan"
    return out, ("" if out else f"the latest report of {project} has no {what} rows")


# ---------------------------------------------------------------- the model

class MissingWeights(SystemExit):
    pass


def finetuned_dir() -> Path:
    return config_path(cfg()["finetuned_path"])


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_finetuned(folder: Path | None = None) -> dict:
    """The fine-tuned weights' train_report.json, after checking the weights are there and were trained on the
    current pairs from the pinned revision. Stops with a message otherwise: never falls back to zero-shot."""
    folder = folder or finetuned_dir()
    how = ("Train them with `caffeinate -i python -m nlp.verify.train_local` (writes them there), or run "
           f"nlp/train_nli.ipynb in Colab and copy MyDrive/pmo-m2-nli/ to {folder} "
           "(verification.nli.finetuned_path in nlp/config/settings.yaml).")
    report_file = folder / "train_report.json"
    if not (folder / "config.json").exists() or not (folder / "model.safetensors").exists() or not report_file.exists():
        raise MissingWeights(f"The fine-tuned NLI weights are not at {folder}. {how}")
    with open(report_file, encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("revision") != cfg()["revision"]:
        raise MissingWeights(f"{report_file} names revision {report.get('revision')!r}, settings pin "
                             f"{cfg()['revision']!r}. {how}")
    if not PAIRS_FILE.exists():
        raise MissingWeights(f"{PAIRS_FILE} is missing, so the weights cannot be checked against their pairs: "
                             "rebuild it with python -m nlp.verify.pairs.")
    if report.get("pairs_sha256") != sha256_of(PAIRS_FILE):
        raise MissingWeights(f"The weights at {folder} were trained on other pairs than {PAIRS_FILE.name}. {how}")
    return report


class Scorer:
    """P(entailment), P(neutral), P(contradiction) for (premise, hypothesis) pairs, cached on disk."""

    def __init__(self, source: str, revision: str | None, key: str):
        self.source, self.revision, self.key = source, revision, key
        self._model = self._tokenizer = None
        self.cache_file = CACHE_DIR / f"{key}.jsonl"
        self.cache: dict[str, list[float]] = {}
        if self.cache_file.exists():
            with open(self.cache_file, encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self.cache[row["k"]] = row["p"]

    @staticmethod
    def pair_key(premise: str, hypothesis: str) -> str:
        return hashlib.sha256(f"{premise}\x00{hypothesis}".encode()).hexdigest()

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            torch.manual_seed(0)
            self._tokenizer = AutoTokenizer.from_pretrained(self.source, revision=self.revision)
            # fp32 always: the checkpoint is stored in float16, which transformers 5 keeps by default, and the
            # model card says mDeBERTa does not support fp16.
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.source, revision=self.revision, use_safetensors=True, dtype=torch.float32).eval()
            names = {i: n.lower() for i, n in self._model.config.id2label.items()}
            self._order = [next(i for i, n in names.items() if n.startswith(label)) for label in NLI_LABELS]
        return self._model, self._tokenizer

    def scores(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        keys = [self.pair_key(p, h) for p, h in pairs]
        todo = sorted({k: pair for k, pair in zip(keys, pairs, strict=True) if k not in self.cache}.items())
        if todo:
            import torch

            model, tokenizer = self._load()
            size = cfg()["batch_size"]
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, "a", encoding="utf-8") as out:
                for start in range(0, len(todo), size):
                    chunk = todo[start:start + size]
                    batch = tokenizer([p for _, (p, _) in chunk], [h for _, (_, h) in chunk], return_tensors="pt",
                                      truncation=True, max_length=cfg()["max_length"], padding=True)
                    with torch.no_grad():
                        probs = model(**batch).logits.softmax(-1)
                    for (key, _), row in zip(chunk, probs.tolist(), strict=True):
                        p = [round(row[i], 6) for i in self._order]
                        self.cache[key] = p
                        out.write(json.dumps({"k": key, "p": p}) + "\n")
        return [self.cache[k] for k in keys]


@lru_cache(maxsize=1)
def zero_shot_scorer() -> Scorer:
    c = cfg()
    name = c["model"].replace("/", "__")
    return Scorer(c["model"], c["revision"], f"zero-shot__{name}__{c['revision'][:12]}__fp32")


@lru_cache(maxsize=1)
def finetuned_scorer() -> Scorer:
    folder = finetuned_dir()
    check_finetuned(folder)
    return Scorer(str(folder), None, f"finetuned__{sha256_of(folder / 'model.safetensors')[:16]}__fp32")


# ---------------------------------------------------------------- the verdict

def about(p: list[float]) -> float:
    """How much the record speaks to the claim at all: 1 - P(neutral)."""
    return 1.0 - p[1]


def scored(claim: dict, tables: Tables, scorer: Scorer) -> tuple[list[tuple[Candidate, list[float]]], str]:
    """Each candidate with its pair probabilities, best 'about' first; or ([], why the claim needs no model)."""
    if claim["type"] == "none":
        return [], "The statement is not of a kind the records hold."
    if not claim.get("project"):
        return [], "The claim does not name a project, so no record can be chosen."
    found, why = candidates(claim, tables)
    if not found:
        return [], f"No record to check against: {why}."
    probs = scorer.scores([(c.premise, claim["claim"]) for c in found])
    ranked = sorted(zip(found, probs, strict=True), key=lambda cp: -about(cp[1]))
    return ranked, ""


def decide(ranked: list[tuple[Candidate, list[float]]], why: str, tau: float) -> dict:
    if not ranked:
        return rules.verdict("not_enough_evidence", why)
    best, p = ranked[0]
    ev = best.evidence
    if about(p) < tau:
        return rules.verdict("not_enough_evidence",
                             f"No record speaks to the claim (best: {ev['ref']}, 1 - P(neutral) = {about(p):.2f}).")
    if p[0] >= p[2]:
        return rules.verdict("consistent", f"The model reads {ev['file']} ({ev['ref']}: {ev['value']}) as "
                                           f"supporting the claim (P = {p[0]:.2f}).", ev)
    return rules.verdict("contradicting", f"The model reads {ev['file']} ({ev['ref']}: {ev['value']}) as "
                                          f"contradicting the claim (P = {p[2]:.2f}).", ev)


def threshold(name: str) -> float:
    value = cfg().get(name)
    if value is None:
        raise SystemExit(f"verification.nli.{name} is not set: choose it on part A of dev_hard with "
                         "python -m nlp.scripts.tune_threshold")
    return float(value)


def verify_zero_shot(claim: dict, tables: Tables | None = None, tau: float | None = None) -> dict:
    ranked, why = scored(claim, tables or default_tables(), zero_shot_scorer())
    return decide(ranked, why, threshold("tau_zero_shot") if tau is None else tau)


def verify_finetuned(claim: dict, tables: Tables | None = None, tau: float | None = None) -> dict:
    scorer = finetuned_scorer()
    ranked, why = scored(claim, tables or default_tables(), scorer)
    return decide(ranked, why, threshold("tau_finetuned") if tau is None else tau)
