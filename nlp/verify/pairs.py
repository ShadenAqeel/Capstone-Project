"""Training pairs for the NLI model (SPEC step 4): claims about train-split projects against their records.

    python -m nlp.verify.pairs

Projects: nlp.data.projects_in("train") only, never a val project (the two development sets use those) and never
a held-out one (projects_in never returns them). A project's evidence is its latest report and that report's
facts, as in the verifiers. Train projects have no task table, so some get an invented one, with task names of
nlp/config/pairs.yaml (none of them a development task).

1. Claims. Per checkable type, up to pairs.per_type claims, from records drawn in turn from the projects that have
   that kind of record. A single-record type (disbursed, pct, closing, closing_original) has one record per
   project, so each of its records gives one consistent and one contradicting claim. Each becomes a claim with nlp.dev.build_dev's Writer: consistent copies the record (sometimes
   rounded), contradicting changes it as the development set does. The sentence comes from a template: the
   Arabic templates of nlp/dev/templates.yaml that are not dev_only, the extra Arabic ones and the English ones
   of pairs.yaml.
2. Rewording. A share of the claims (pairs.reword_share) is written again by pairs.reword.model (Claude Haiku;
   Sonnet wrote dev_hard) from the fact as fields, never from a sentence, with prompts/pairs_reword.md. A
   rewrite is kept only if its value is still there: numbers and dates read back by textnorm (numbers at the
   same decimals); ratings, statuses and owners read by pairs.reader.model (Claude Sonnet), which sees only the
   sentence, its type and the allowed record values (prompts/pairs_read_value.md). terms.yaml plays no part. A
   claim whose rewrite is not kept uses its template sentence. Answers are kept in nlp/verify/pairs_rewrites.json
   and pairs_readings.json, so the pairs rebuild without a key; each stage stops before a call that could take
   its own spend past its budget_usd.
3. Pairs. Premise: a record written as a sentence by nlp.verify.nli.record_sentence, exactly as the verifiers
   write it. Hypothesis: the claim sentence. The claim's own record gives a consistent or contradicting pair.
   not_enough_evidence pairs put the claim against a record it is not about: another field (single-record types,
   now and then), another record of the project, preferably one with the same value, or a record of another
   train project with another name.
   A claim is not used when its sentence is, by chance, a sentence of either development set (a rating has six
   values and few wordings), or when its contradicting value differs from the record only in case (one action
   plan writes the same owner as Client and client).
4. Split. pairs.check_share of the train projects form the notebook's validation slice (part "check"), by project.

Writes nlp/verify/pairs.jsonl and nlp/results/step4_pairs_summary.json.
"""
import json
import random
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache

import yaml

from nlp import data
from nlp.dev.build_dev import TEMPLATES_FILE, Evidence, Project, Writer
from nlp.extract.common import sentences
from nlp.llm.client import LLMOutputError, LLMRequest, get_client, parse_json
from nlp.schema import CLAIM_TYPES
from nlp.settings import NLP_ROOT, config_path, load_yaml, settings
from nlp.textnorm import numbers_written, parse_date
from nlp.verify import nli
from nlp.verify.rules import Tables

VERIFY_DIR = NLP_ROOT / "verify"
PAIRS = VERIFY_DIR / "pairs.jsonl"
REWRITES = VERIFY_DIR / "pairs_rewrites.json"
READINGS = VERIFY_DIR / "pairs_readings.json"
SUMMARY = NLP_ROOT / "results" / "step4_pairs_summary.json"
TASK_FILE = "train_tasks.csv"                    # the invented task table, as a file name in evidence refs
NLI_LABEL = {"consistent": "entailment", "not_enough_evidence": "neutral", "contradicting": "contradiction"}
SINGLE_RECORD = ("disbursed", "pct", "closing", "closing_original")
OTHER_FIELD = {"disbursed": "pct", "pct": "disbursed", "closing": "closing_original", "closing_original": "closing"}
TEXT_TYPES = ("rating", "action_status", "action_owner", "task_status")
CHECKABLE = tuple(t for t in CLAIM_TYPES if t != "none")


def cfg() -> dict:
    return settings()["pairs"]


@lru_cache(maxsize=1)
def vocab() -> tuple[dict, dict]:
    """(development templates.yaml, pairs.yaml)."""
    with open(TEMPLATES_FILE, encoding="utf-8") as handle:
        dev = yaml.safe_load(handle)
    return dev, load_yaml(config_path(cfg()["vocab_file"]))


def dev_only_ids() -> set[str]:
    dev, _ = vocab()
    return {t["id"] for items in dev["templates"].values() for t in items if t.get("dev_only")}


# ---------------------------------------------------------------- train projects and their records

def latest_reports(projects: frozenset[str], folder) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for r in data.read_csv(folder / "reports.csv"):
        if r["project_id"] in projects:
            key = (r["report_date"], float(r["seq_no"] or 0), r["doc_id"])
            best = latest.get(r["project_id"])
            if best is None or key > (best["report_date"], float(best["seq_no"] or 0), best["doc_id"]):
                latest[r["project_id"]] = r
    return latest


def development_sentences() -> set[str]:
    """Every claim sentence of the two development sets: a pair never uses one."""
    return {r["claim_text_ar"].strip() for f in ("dev", "dev_hard")
            for r in data.read_csv(NLP_ROOT / f / "dev_claims.csv")}


def load_train(folder=None) -> tuple[list[Project], list[dict]]:
    """(train projects with their latest report and its facts, those facts). Only projects_in("train")."""
    folder = folder or data.data_dir()
    train = data.projects_in("train", folder)
    names = {r["project_id"]: r["project_name"] for r in data.read_csv(folder / "projects.csv")}
    latest = latest_reports(train, folder)
    docs = {r["doc_id"] for r in latest.values()}
    facts = [f for f in data.read_csv(folder / "facts.csv") if f["doc_id"] in docs]
    by_doc: dict[str, list[dict]] = {}
    for f in facts:
        by_doc.setdefault(f["doc_id"], []).append(f)
    projects = [Project(p, names.get(p) or r["title"], r, by_doc.get(r["doc_id"], [])) for p, r in sorted(latest.items())]
    return projects, facts


def invent_tasks(projects: list[Project], rng: random.Random) -> list[dict]:
    """A task table for pairs.task_projects train projects: tasks of pairs.yaml, statuses as at the report date."""
    c, (_, pv) = cfg(), vocab()
    chosen = sorted(rng.sample(projects, min(c["task_projects"], len(projects))), key=lambda p: p.project_id)
    rows = []
    for n, project in enumerate(chosen, start=1):
        status_date = date.fromisoformat(project.report["report_date"])
        start = status_date - timedelta(days=rng.randint(200, 500))
        tasks = []
        for k, task in enumerate(rng.sample(pv["tasks"], c["tasks_per_project"]), start=1):
            duration = rng.randint(30, 180)
            finish = start + timedelta(days=duration)
            if finish <= status_date:
                status = "Completed"
            elif start <= status_date:
                status = "In progress"
            else:
                status = "Not started"
            tasks.append({"project_id": project.project_id, "task_id": f"T{n:02d}{k}", "task_name": task["en"],
                          "task_name_ar": task["ar"], "planned_start": start.isoformat(),
                          "planned_finish": finish.isoformat(), "status": status,
                          "status_date": status_date.isoformat(), "responsible": rng.choice(pv["roles"])})
            start = finish - timedelta(days=rng.randint(0, 20))
        project.tasks = tasks
        rows += tasks
    return rows


def options(project: Project) -> dict[str, list[Evidence]]:
    """Project.options() of the development builder, plus the risk rating, minus values its Writer cannot change."""
    dev, _ = vocab()
    out = project.options()
    if project.report.get("risk_curr"):
        doc = project.report["doc_id"]
        out.setdefault("rating", []).append(Evidence("rating", project.report["risk_curr"], "reports.csv",
                                                     f"{doc}:risk_curr", fill={"kind": "risk_curr"}))
    out["rating"] = [e for e in out.get("rating", []) if e.true_value in dev["rating_scale"]]
    out["action_status"] = [e for e in out.get("action_status", []) if e.true_value in dev["action_status"]]
    return {t: v for t, v in out.items() if v}


# ---------------------------------------------------------------- claims

def english_fill(ev: Evidence, value: str, rng: random.Random) -> dict:
    _, pv = vocab()
    t = ev.claim_type
    if t == "disbursed":
        return {"amount": value, "currency": rng.choice(["US$", "USD"]) if ev.extra["currency"] == "USD" else "EUR"}
    if t == "pct":
        return {"pct": value}
    if t in ("closing", "closing_original", "task_finish"):
        day = date.fromisoformat(value)
        fill = {"date": nli.english_date(value) if rng.random() < 0.5 else day.strftime("%d-%b-%Y")}
        if t == "task_finish":
            fill["task"] = task_english(ev.fill["task"])
        return fill
    if t == "rating":
        kind = pv["rating_kind_en"][ev.fill["kind"]]
        return {"rating": value, "rating_kind": kind, "rating_kind_cap": kind[0].upper() + kind[1:]}
    if t == "action_status":
        return {"action": ev.fill["action"], "status": value.lower()}
    if t == "action_owner":
        return {"action": ev.fill["action"], "owner": value}
    if t == "indicator":
        unit = "%" if ev.extra["unit"] == "Percentage" else ""
        return {"indicator": ev.fill["indicator"], "field": pv["indicator_field_en"][ev.fill["field"]],
                "value": value + unit}
    if t == "task_status":
        return {"task": task_english(ev.fill["task"]), "status": value.lower()}
    raise ValueError(t)


def task_english(arabic: str) -> str:
    _, pv = vocab()
    return next(t["en"] for t in pv["tasks"] if t["ar"] == arabic)


def subject(ev: Evidence) -> str:
    """What a claim is about, in the records' English: shown to the rewording model in place of a sentence."""
    _, pv = vocab()
    t = ev.claim_type
    if t == "disbursed":
        return f"amount disbursed from the project's financing, in millions of {ev.extra['currency']}"
    if t == "pct":
        return "share of the project's financing disbursed, in percent"
    if t == "closing":
        return "the project's closing date in force (after any extension)"
    if t == "closing_original":
        return "the project's original closing date, set at approval"
    if t == "rating":
        return f"the rating of {pv['rating_kind_en'][ev.fill['kind']]}"
    if t == "action_status":
        return f"the status of the action-plan item \"{ev.fill['action']}\""
    if t == "action_owner":
        return f"the party responsible for the action-plan item \"{ev.fill['action']}\""
    if t == "indicator":
        return (f"the {pv['indicator_field_en'][ev.fill['field']]} of the results indicator \"{ev.fill['indicator']}\" "
                f"(unit: {ev.extra['unit']})")
    if t == "task_finish":
        return f"the planned finish date of the task \"{task_english(ev.fill['task'])}\""
    if t == "task_status":
        return f"the status of the task \"{task_english(ev.fill['task'])}\""
    raise ValueError(t)


def item_of(ev: Evidence) -> str | None:
    """The English name of the item a claim is about, or None for types without items."""
    if ev.claim_type in ("indicator",):
        return ev.fill["indicator"]
    if ev.claim_type in ("action_status", "action_owner"):
        return ev.fill["action"]
    if ev.claim_type in ("task_finish", "task_status"):
        return task_english(ev.fill["task"])
    return None


def draw(projects: list[Project], rng: random.Random) -> dict[str, list[tuple[Project, Evidence]]]:
    """Up to pairs.per_type records per type, taken in turn from the projects that have that type."""
    by_type: dict[str, list[list[tuple[Project, Evidence]]]] = {t: [] for t in CHECKABLE}
    for project in projects:
        for t, evs in sorted(options(project).items()):
            evs = list(evs)
            rng.shuffle(evs)
            by_type[t].append([(project, e) for e in evs])
    out = {}
    for t, queues in by_type.items():
        rng.shuffle(queues)
        picked: list[tuple[Project, Evidence]] = []
        while queues and len(picked) < cfg()["per_type"]:
            for q in list(queues):
                if q and len(picked) < cfg()["per_type"]:
                    picked.append(q.pop())
                if not q:
                    queues.remove(q)
        out[t] = picked
    return out


def make_claims(projects: list[Project], check: frozenset[str], rng: random.Random) -> list[dict]:
    dev, pv = vocab()
    dev_vocab = {**dev, "rating_kind": {**dev["rating_kind"], **pv["rating_kind_ar"]}}
    writer = Writer(dev_vocab, cfg(), rng)
    hidden = dev_only_ids()
    claims = []
    for t, picked in draw(projects, rng).items():
        if t in SINGLE_RECORD:          # one record per project: each gives a consistent and a contradicting claim
            picked = [pe for pe in picked[:cfg()["per_type"] // 2] for _ in range(2)]
            labels = ["consistent", "contradicting"] * (len(picked) // 2)
        else:
            labels = ["consistent", "contradicting"] * (len(picked) // 2 + 1)
            labels = labels[:len(picked)]
            rng.shuffle(labels)
        for n, ((project, ev), label) in enumerate(zip(picked, labels, strict=True), start=1):
            fill, value, error = writer.claim(ev, label)
            english = t in pv["templates_en"] and rng.random() < cfg()["english_share"]
            if english:
                template = rng.choice(pv["templates_en"][t])
                text = template["text"].format(**english_fill(ev, value, rng))
            else:
                pool = [x for x in dev["templates"][t] if x["id"] not in hidden] + pv["templates_ar"].get(t, [])
                template = rng.choice(pool)
                text = template["text"].format(**fill)
            kind = CLAIM_TYPES[t]
            fact = {"type": t, "subject": subject(ev), "value": value,
                    "register": rng.choice(pv["registers"])}
            if kind == "number":
                fact["number_form"] = rng.choice(pv["number_forms"])
            elif kind == "date":
                fact["date_form"] = rng.choice(pv["date_forms"])
            if item_of(ev):
                fact["item_form"] = rng.choice(pv["item_forms"])
            if t == "action_owner":
                fact["note"] = "write the owner exactly as given, in Latin letters"
            claims.append({"claim_id": f"{t}-{n:04d}", "project": project.project_id, "type": t, "label": label,
                           "value": value, "record_value": ev.true_value, "ref": ev.evidence_ref, "error_type": error,
                           "item": item_of(ev), "template_id": template["id"], "lang": "en" if english else "ar",
                           "template_sentence": text, "part": "check" if project.project_id in check else "fit",
                           "reword": rng.random() < cfg()["reword_share"], "fact": fact,
                           "owners": ev.extra.get("owners")})
    return claims


# ---------------------------------------------------------------- the two model stages

REWORD_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "string"}, "sentence": {"type": "string"}},
        "required": ["id", "sentence"], "additionalProperties": False}}},
    "required": ["claims"], "additionalProperties": False,
}
READER_SCHEMA = {
    "type": "object",
    "properties": {"values": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "string"}, "value": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "required": ["id", "value"], "additionalProperties": False}}},
    "required": ["values"], "additionalProperties": False,
}


def _stage(store_path, stage_cfg: dict, items: list[dict], message, schema: dict, answer_key: str, field: str,
           stored_key: str) -> dict:
    """Ask stage_cfg's model about the items not answered yet, in batches; keep every answer in store_path.
    message(batch) -> the user message. Stops before a call that could take this stage's spend past its budget."""
    stored = json.loads(store_path.read_text(encoding="utf-8")) if store_path.exists() else {stored_key: {}, "calls": []}
    system = config_path(stage_cfg["prompt_file"]).read_text(encoding="utf-8")
    spent = sum(c["cost_usd"] for c in stored["calls"])
    todo = [i for i in items if i["id"] not in stored[stored_key]]
    client = None
    for start in range(0, len(todo), stage_cfg["batch"]):
        batch = todo[start:start + stage_cfg["batch"]]
        client = client or get_client()
        request = LLMRequest(model=stage_cfg["model"], system=system, user=message(batch), json_schema=schema,
                             max_tokens=stage_cfg["max_tokens"], effort=stage_cfg["effort"])
        worst = client._cost(request.model, len(request.system) + len(request.user), request.max_tokens)
        if spent + worst > stage_cfg["budget_usd"]:
            raise SystemExit(f"{store_path.name}: stopped with {len(todo) - start} items left; spent {spent:.4f} USD, "
                             f"the next call could cost {worst:.4f}, budget {stage_cfg['budget_usd']}")
        answer = client.complete(request)
        spent += 0.0 if answer.cached else answer.cost_usd
        stored["calls"].append({"model": request.model, "cached": answer.cached, "items": len(batch),
                                "input_tokens": answer.input_tokens, "output_tokens": answer.output_tokens,
                                "cost_usd": 0.0 if answer.cached else answer.cost_usd, "stop_reason": answer.stop_reason})
        try:
            found = {a["id"]: a[field] for a in parse_json(answer)[answer_key]}
        except (LLMOutputError, KeyError, TypeError):
            found = {}
        for item in batch:
            stored[stored_key][item["id"]] = {**({"sentence": item["sentence"]} if "sentence" in item else {}),
                                              field: found.get(item["id"])}
        store_path.write_text(json.dumps(stored, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return stored


def reword(claims: list[dict]) -> dict:
    items = [{"id": c["claim_id"], **c["fact"]} for c in claims if c["reword"]]

    def message(batch):
        return "Facts (JSON):\n" + json.dumps(batch, ensure_ascii=False, indent=1)
    return _stage(REWRITES, cfg()["reword"], items, message, REWORD_SCHEMA, "claims", "sentence", "claims")


@lru_cache(maxsize=1)
def allowed_statuses(folder=None) -> list[str]:
    folder = folder or data.data_dir()
    train = data.projects_in("train", folder)
    return sorted({f["value"] for f in data.read_csv(folder / "facts.csv") if f["project_id"] in train
                   and f["section"] == "action_plan" and f["field"] == "status" and f["value"]})


def allowed(claim: dict) -> list[str]:
    dev, _ = vocab()
    return {"rating": list(dev["rating_scale"]), "action_status": allowed_statuses(),
            "task_status": ["Completed", "In progress", "Not started"],
            "action_owner": claim.get("owners") or []}[claim["type"]]


def read_values(claims: list[dict], rewrites: dict) -> dict:
    """claim_id -> the value the reader reads in the reworded sentence, for ratings, statuses and owners."""
    items = []
    for c in claims:
        r = (rewrites["claims"].get(c["claim_id"]) or {}).get("sentence")
        if c["reword"] and c["type"] in TEXT_TYPES and r and sentences(r.strip()) == [r.strip()]:
            items.append({"id": c["claim_id"], "type": c["type"], "sentence": r.strip(), "allowed": allowed(c)})
    stored = json.loads(READINGS.read_text(encoding="utf-8")) if READINGS.exists() else {"values": {}, "calls": []}
    stale = [i["id"] for i in items if i["id"] in stored["values"] and stored["values"][i["id"]]["sentence"] != i["sentence"]]
    for claim_id in stale:                       # read again when the sentence changed
        del stored["values"][claim_id]
    if stale:
        READINGS.write_text(json.dumps(stored, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def message(batch):
        return "Sentences (JSON):\n" + json.dumps(batch, ensure_ascii=False, indent=1)
    return _stage(READINGS, cfg()["reader"], items, message, READER_SCHEMA, "values", "value", "values")


def same_number(written: str, claimed: str) -> bool:
    try:
        a, b = Decimal(written), Decimal(claimed.replace(",", ""))
    except InvalidOperation:
        return False
    places = lambda s: len(s.split(".")[1]) if "." in s else 0  # noqa: E731
    return a == b and places(written) == places(claimed.replace(",", ""))


def keep_rewrite(claim: dict, sentence: str | None, reading: str | None) -> str:
    """'' when the reworded sentence still states the claim's value, else why it is not kept.
    Numbers and dates: read back by textnorm. Ratings, statuses, owners: the reader's value (never terms.yaml)."""
    if not sentence or not sentence.strip():
        return "no rewrite returned"
    sentence = sentence.strip()
    if sentences(sentence) != [sentence]:
        return "not one sentence"
    kind = CLAIM_TYPES[claim["type"]]
    if kind == "number":
        return "" if any(same_number(n, claim["value"]) for n in numbers_written(sentence)) else "number not read back"
    if kind == "date":
        read = parse_date(sentence)
        return "" if read is not None and read.isoformat() == claim["value"] else "date not read back"
    if reading is None:
        return "reader found no allowed value"
    same = " ".join(str(reading).split()).casefold() == " ".join(claim["value"].split()).casefold()
    return "" if same else "reader read another value"


# ---------------------------------------------------------------- pairs

def build(folder=None, ask_models: bool = True) -> tuple[list[dict], dict]:
    folder = folder or data.data_dir()
    c = cfg()
    rng = random.Random(c["seed"])
    projects, facts = load_train(folder)
    tasks = invent_tasks(projects, rng)
    ids = sorted(p.project_id for p in projects)
    check = frozenset(rng.sample(ids, round(len(ids) * c["check_share"])))
    claims = make_claims(projects, check, rng)

    stored = reword(claims) if ask_models else (json.loads(REWRITES.read_text(encoding="utf-8")) if REWRITES.exists()
                                                else {"claims": {}, "calls": []})
    readings = read_values(claims, stored) if ask_models else (
        json.loads(READINGS.read_text(encoding="utf-8")) if READINGS.exists() else {"values": {}, "calls": []})
    drops: Counter = Counter()
    for claim in claims:
        claim["sentence"], claim["reworded"] = claim["template_sentence"], False
        if not claim["reword"]:
            continue
        sentence = (stored["claims"].get(claim["claim_id"]) or {}).get("sentence")
        reading = (readings["values"].get(claim["claim_id"]) or {}).get("value")
        why = keep_rewrite(claim, sentence, reading)
        if why:
            drops[(claim["type"], why)] += 1
        else:
            claim["sentence"], claim["reworded"] = sentence.strip(), True

    tables = Tables.from_rows([p.report for p in projects], facts, {TASK_FILE: tasks})
    pool: dict[str, list[tuple[str, nli.Candidate]]] = {}     # type -> (project, record) over all train projects
    for t in CHECKABLE:
        for p in ids:
            found, _ = nli.candidates({"project": p, "type": t}, tables)
            pool.setdefault(t, []).extend((p, x) for x in found)

    neg = c["negatives"]
    pairs, skipped = [], []
    development = development_sentences()
    not_used: Counter = Counter()
    for claim in claims:
        t, project = claim["type"], claim["project"]
        if claim["sentence"].strip() in development:     # by chance the same words as a development claim
            not_used["sentence of a development claim"] += 1
            continue
        if (CLAIM_TYPES[t] == "text" and claim["label"] == "contradicting"
                and claim["value"].strip().casefold() == claim["record_value"].strip().casefold()):
            not_used["contradicting value differs from the record only in case"] += 1   # e.g. Client / client
            continue
        found, _ = nli.candidates({"project": project, "type": t}, tables)
        own = [x for x in found if x.evidence["ref"] == claim["ref"]]
        if not own:
            raise ValueError(f"{claim['claim_id']}: no record with ref {claim['ref']}")
        if len({x.evidence["value"] for x in own}) > 1:     # one item listed twice with two values: no label
            skipped.append(claim["claim_id"])
            continue
        chosen = [(own[0], claim["label"], "own")]
        if t in SINGLE_RECORD:
            if rng.random() < neg["single_record_rate"]:
                other, _ = nli.candidates({"project": project, "type": OTHER_FIELD[t]}, tables)
                chosen += [(x, "not_enough_evidence", "other_field") for x in other[:1]]
        else:
            others = [x for x in found if x.premise != own[0].premise and x.evidence["ref"] != claim["ref"]]
            foreign = [x for p, x in pool[t] if p != project and t != "rating"
                       and (claim["item"] or "").casefold() not in x.premise.casefold()]
            same_value = [x for x in others if nli.plain_number(x.evidence["value"]).casefold()
                          == nli.plain_number(own[0].evidence["value"]).casefold()]
            roll = rng.random()
            if foreign and (roll < neg["other_project_share"] or not others):
                chosen.append((rng.choice(foreign), "not_enough_evidence", "other_project"))
            elif same_value and rng.random() < neg["same_value_share"]:
                chosen.append((rng.choice(same_value), "not_enough_evidence", "same_value"))
            elif others:
                chosen.append((rng.choice(others), "not_enough_evidence", "other_record"))
        for k, (record, label, how) in enumerate(chosen):
            pairs.append({"pair_id": f"{claim['claim_id']}-{k}", "claim_id": claim["claim_id"], "project": project,
                          "type": t, "label": label, "nli_label": NLI_LABEL[label], "premise": record.premise,
                          "hypothesis": claim["sentence"], "value": claim["value"],
                          "record_value": record.evidence["value"], "record_ref": record.evidence["ref"],
                          "negative": how, "template_id": claim["template_id"], "lang": claim["lang"],
                          "reworded": claim["reworded"], "part": claim["part"]})

    calls = stored["calls"], readings["calls"]
    summary = {
        "what": "step 4 training pairs: claims about train-split projects against their records",
        "train_projects": len(ids), "check_projects": len(check),
        "projects_with": {t: len({x["project"] for x in claims if x["type"] == t}) for t in CHECKABLE},
        "train_projects_with_records": {
            "indicator": len({f["project_id"] for f in facts if f["section"] == "indicator"}),
            "action_plan": len({f["project_id"] for f in facts if f["section"] == "action_plan"})},
        "task_table_projects": len({t["project_id"] for t in tasks}),
        "claims": len(claims), "claims_skipped_ambiguous_record": skipped, "claims_not_used": dict(not_used), "claims_by_type": dict(Counter(x["type"] for x in claims)),
        "claims_by_part": dict(Counter(x["part"] for x in claims)),
        "claims_english": sum(x["lang"] == "en" for x in claims),
        "sent_to_reword": sum(x["reword"] for x in claims), "reworded_kept": sum(x["reworded"] for x in claims),
        "reword_not_kept": {f"{t}: {why}": n for (t, why), n in sorted(drops.items())},
        "pairs": len(pairs), "pairs_by_label": dict(Counter(p["label"] for p in pairs)),
        "pairs_by_part": dict(Counter(p["part"] for p in pairs)),
        "pairs_by_negative": dict(Counter(p["negative"] for p in pairs)),
        "pairs_by_type_and_label": {t: dict(Counter(p["label"] for p in pairs if p["type"] == t)) for t in CHECKABLE},
        "reword_model": c["reword"]["model"], "reword_calls": len(calls[0]),
        "reword_cost_usd": round(sum(x["cost_usd"] for x in calls[0]), 6),
        "reader_model": c["reader"]["model"], "reader_calls": len(calls[1]),
        "reader_cost_usd": round(sum(x["cost_usd"] for x in calls[1]), 6),
    }
    return pairs, summary


def main() -> None:
    pairs, summary = build()
    with open(PAIRS, "w", encoding="utf-8", newline="\n") as out:
        for p in pairs:
            out.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
    summary["pairs_sha256"] = nli.sha256_of(PAIRS)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
