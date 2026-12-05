"""Build the development set (SPEC step 1): short Arabic status reports and their labeled claims.

    python -m nlp.dev.build_dev

Writes, under nlp/dev/:
    reports/dNN.txt      one short Arabic status report per file
    dev_claims.csv       the labeled claims, in the columns of the test file, plus template_id and value_text
                         (the words of the sentence that state the value, used to show the LLM extractor examples)
    dev_portfolio.csv    an invented task table for a few development projects, in demo_portfolio.csv's columns

Only val-split projects are used (nlp.data.projects_in("val"), which never returns a held-out project).
A project's evidence is its latest status report in reports.csv and that report's rows in facts.csv.
Each report has 2 consistent, 2 contradicting and 1 not-enough-evidence claim (settings: dev.per_report):
a consistent claim copies a record (numbers sometimes rounded, as reports write them), a contradicting one
changes it in one of the ways the README lists, and a `none` claim states something no record holds.
Everything random comes from one seeded generator, so the same settings give the same files.
"""
import calendar
import csv
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import yaml

from nlp import data
from nlp.settings import NLP_ROOT, settings
from nlp.textnorm import format_date_long

DEV_DIR = NLP_ROOT / "dev"
TEMPLATES_FILE = DEV_DIR / "templates.yaml"
CLAIM_COLUMNS = ("claim_id", "report_file", "project_id", "claim_text_ar", "claim_type", "claimed_value", "label",
                 "true_value", "evidence_file", "evidence_ref", "error_type", "checked_by", "template_id", "value_text")
PORTFOLIO_COLUMNS = ("project_id", "project_name", "task_id", "task_name", "task_name_ar", "duration_days",
                     "predecessors", "planned_start", "planned_finish", "status", "pct_complete", "status_date",
                     "responsible", "accountable", "consulted", "informed")
TO_INDIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
VALUE_FIELD = {"disbursed": "amount", "pct": "pct", "closing": "date", "closing_original": "date", "rating": "rating",
               "action_status": "status", "action_owner": "owner", "indicator": "value", "task_finish": "date",
               "task_status": "status"}
WRITTEN_UNITS = {"Number": "", "Percentage": "%"}       # indicator units whose values are written as numbers


# ---------------------------------------------------------------- numbers and dates

def round_half_up(value: float, decimals: int) -> Decimal:
    return Decimal(str(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def decimals_of(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def same_at_written_precision(written: str, record: float) -> bool:
    """The verifier's rule (SPEC step 3): a number equals the record rounded to the precision written."""
    return round_half_up(record, decimals_of(written)) == Decimal(written)


def written(value: float | Decimal, decimals: int) -> str:
    return str(round_half_up(float(value), decimals))


def month_end(day: date, months: int) -> date:
    month = day.month - 1 + months
    year, month = day.year + month // 12, month % 12 + 1
    return date(year, month, calendar.monthrange(year, month)[1])


def parse_number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except (AttributeError, ValueError):
        return None


# ---------------------------------------------------------------- evidence

@dataclass
class Evidence:
    """What the records hold for one claim of one type."""
    claim_type: str
    true_value: str                  # the record's value, as stored
    evidence_file: str
    evidence_ref: str
    fill: dict = field(default_factory=dict)    # template fields that name the thing (rating kind, action, ...)
    extra: dict = field(default_factory=dict)   # what a contradiction needs (unit, other owners, ...)


@dataclass
class Project:
    project_id: str
    name: str
    report: dict                     # latest reports.csv row
    facts: list[dict]                # facts.csv rows of that report
    tasks: list[dict] = field(default_factory=list)

    def options(self) -> dict[str, list[Evidence]]:
        """Every claim the records can check, by type."""
        r, doc = self.report, self.report["doc_id"]
        out: dict[str, list[Evidence]] = {}

        def add(ev: Evidence):
            out.setdefault(ev.claim_type, []).append(ev)

        if r["currency"] in ("USD", "EUR") and parse_number(r["disbursed_m"]) is not None:
            add(Evidence("disbursed", r["disbursed_m"], "reports.csv", f"{doc}:disbursed_m", extra={"currency": r["currency"]}))
        if parse_number(r["pct_disbursed"]) is not None:
            add(Evidence("pct", r["pct_disbursed"], "reports.csv", f"{doc}:pct_disbursed"))
        if r["rev_closing"]:
            add(Evidence("closing", r["rev_closing"], "reports.csv", f"{doc}:rev_closing", extra={"orig": r["orig_closing"]}))
        if r["orig_closing"]:
            add(Evidence("closing_original", r["orig_closing"], "reports.csv", f"{doc}:orig_closing"))
        for column in ("pdo_curr", "ip_curr"):
            if r[column]:
                add(Evidence("rating", r[column], "reports.csv", f"{doc}:{column}", fill={"kind": column}))

        actions: dict[str, dict] = {}
        for f in self.facts:
            if f["section"] == "action_plan":
                actions.setdefault(f["item"], {})[f["field"]] = f["value"]
        owners = sorted({a["responsibility"] for a in actions.values() if a.get("responsibility")})
        for item, values in sorted(actions.items()):
            if values.get("status"):
                add(Evidence("action_status", values["status"], "facts.csv", f"{doc}|action_plan|{item}|status",
                             fill={"action": item}))
            if values.get("responsibility") and len(owners) > 1:
                add(Evidence("action_owner", values["responsibility"], "facts.csv",
                             f"{doc}|action_plan|{item}|responsibility", fill={"action": item},
                             extra={"owners": owners}))

        for f in self.facts:
            if (f["section"] == "indicator" and f["field"] in ("current", "target") and f["unit"] in WRITTEN_UNITS
                    and parse_number(f["value"]) is not None and "«" not in f["item"] and "»" not in f["item"]):
                add(Evidence("indicator", f["value"], "facts.csv", f"{doc}|indicator|{f['item']}|{f['field']}",
                             fill={"indicator": f["item"], "field": f["field"]}, extra={"unit": f["unit"]}))

        for t in self.tasks:
            add(Evidence("task_finish", t["planned_finish"], "dev_portfolio.csv", f"{t['task_id']}:planned_finish",
                         fill={"task": t["task_name_ar"]}))
            add(Evidence("task_status", t["status"], "dev_portfolio.csv", f"{t['task_id']}:status",
                         fill={"task": t["task_name_ar"]}))
        return out


def load_projects(folder: Path) -> list[Project]:
    val = data.projects_in("val", folder)
    names = {r["project_id"]: r["project_name"] for r in data.read_csv(folder / "projects.csv")}
    latest: dict[str, dict] = {}
    for r in data.read_csv(folder / "reports.csv"):
        if r["project_id"] in val:
            key = (r["report_date"], float(r["seq_no"] or 0), r["doc_id"])
            best = latest.get(r["project_id"])
            if best is None or key > (best["report_date"], float(best["seq_no"] or 0), best["doc_id"]):
                latest[r["project_id"]] = r
    docs = {r["doc_id"] for r in latest.values()}
    facts: dict[str, list[dict]] = {}
    for f in data.read_csv(folder / "facts.csv"):
        if f["doc_id"] in docs:
            facts.setdefault(f["doc_id"], []).append(f)
    return [Project(p, names.get(p) or r["title"], r, facts.get(r["doc_id"], [])) for p, r in sorted(latest.items())]


# ---------------------------------------------------------------- the invented task table

def build_portfolio(projects: list[Project], vocab: dict, cfg: dict, rng: random.Random) -> list[dict]:
    """Tasks for the dev.task_projects projects with the latest reports. Statuses follow the plan at the report date."""
    chosen = sorted(projects, key=lambda p: (p.report["report_date"], p.project_id))[-cfg["task_projects"]:]
    rows = []
    for index, project in enumerate(sorted(chosen, key=lambda p: p.project_id)):
        status_date = date.fromisoformat(project.report["report_date"])
        start = status_date - timedelta(days=rng.randint(200, 400))
        prefix = "D" + "ABCDEFGHJK"[index]
        for k, task in enumerate(vocab["tasks"][:cfg["tasks_per_project"]], start=1):
            duration = rng.randint(45, 150)
            finish = start + timedelta(days=duration)
            if finish <= status_date:
                status, pct = "Completed", 100
            elif start <= status_date:
                status, pct = "In progress", round(100 * (status_date - start).days / duration)
            else:
                status, pct = "Not started", 0
            roles = rng.sample(vocab["roles"], 4)
            rows.append({"project_id": project.project_id, "project_name": project.name, "task_id": f"{prefix}{k}",
                         "task_name": task["en"], "task_name_ar": task["ar"], "duration_days": duration,
                         "predecessors": f"{prefix}{k - 1}" if k > 1 else "", "planned_start": start.isoformat(),
                         "planned_finish": finish.isoformat(), "status": status, "pct_complete": pct,
                         "status_date": status_date.isoformat(), "responsible": roles[0], "accountable": roles[1],
                         "consulted": roles[2], "informed": roles[3]})
            start = finish
        project.tasks = [r for r in rows if r["project_id"] == project.project_id]
    return rows


# ---------------------------------------------------------------- writing one claim

class Writer:
    def __init__(self, vocab: dict, cfg: dict, rng: random.Random):
        self.vocab, self.cfg, self.rng = vocab, cfg, rng

    def digits(self, text: str) -> str:
        return text.translate(TO_INDIC) if self.rng.random() < self.cfg["share_arabic_indic_digits"] else text

    def date(self, iso: str) -> str:
        day = date.fromisoformat(iso)
        text = f"{day.day:02d}/{day.month:02d}/{day.year}" if self.rng.random() < self.cfg["share_numeric_dates"] \
            else format_date_long(day)
        return self.digits(text)

    def number(self, record: float, decimals: int, consistent: bool) -> str:
        """A consistent number at the record's precision or, sometimes, one place coarser."""
        if consistent and decimals > 0 and self.rng.random() < self.cfg["share_rounded"]:
            decimals = self.rng.choice(range(decimals))
        return written(record, decimals)

    def claim(self, ev: Evidence, label: str) -> tuple[dict, str, str]:
        """(template fields, claimed value, error type) for one claim with the given label."""
        rng, vocab, consistent = self.rng, self.vocab, label == "consistent"
        t = ev.claim_type
        error = ""
        if t in ("disbursed", "pct", "indicator"):
            record = parse_number(ev.true_value)
            decimals = min(decimals_of(ev.true_value), 2)
            if t == "indicator" and record == int(record):
                decimals = 0
            if consistent:
                value = self.number(record, decimals, True)
            else:
                while True:
                    if t == "disbursed":
                        candidate, error = (record * rng.uniform(1.1, 1.4) if record else rng.uniform(1, 20)), "inflated_amount"
                    elif t == "pct":
                        step = rng.uniform(5, 20)
                        candidate, error = (record + step if record <= 80 else record - step), "inflated_percentage" if record <= 80 else "wrong_percentage"
                    else:
                        candidate = record * rng.choice((0.5, 0.7, 1.3, 1.5, 2.0)) if record else rng.randint(5, 50)
                        error = "wrong_target" if ev.fill["field"] == "target" else "wrong_indicator_value"
                    value = written(candidate, decimals)
                    if not same_at_written_precision(value, record) and Decimal(value) >= 0:
                        break
            if t == "disbursed":
                return {"amount": self.digits(value), "currency": rng.choice(vocab["currency"][ev.extra["currency"]])}, value, error
            if t == "pct":
                return {"pct": self.digits(value)}, value, error
            unit = WRITTEN_UNITS[ev.extra["unit"]]
            return {"indicator": ev.fill["indicator"], "field": vocab["indicator_field"][ev.fill["field"]],
                    "value": self.digits(value) + unit}, value, error

        if t in ("closing", "closing_original", "task_finish"):
            value = ev.true_value
            if not consistent:
                if t == "closing" and ev.extra["orig"] and ev.extra["orig"] != ev.true_value and rng.random() < 0.5:
                    value, error = ev.extra["orig"], "outdated_closing_date"
                elif t == "task_finish":
                    shift = rng.choice((-1, 1)) * rng.randint(15, 60)
                    value, error = (date.fromisoformat(value) + timedelta(days=shift)).isoformat(), "wrong_finish_date"
                else:
                    months = rng.choice((-12, -6, 6, 12, 18))
                    value, error = month_end(date.fromisoformat(value), months).isoformat(), "wrong_date"
            fill = {"date": self.date(value)}
            if t == "task_finish":
                fill["task"] = ev.fill["task"]
            return fill, value, error

        if t == "rating":
            scale = vocab["rating_scale"]
            value = ev.true_value
            if not consistent:
                i = scale.index(value)
                value, error = (scale[i + 1], "overstated_rating") if i + 1 < len(scale) else (scale[i - 1], "understated_rating")
            return {"rating": rng.choice(vocab["rating"][value]), "rating_kind": vocab["rating_kind"][ev.fill["kind"]]}, value, error

        if t in ("action_status", "task_status"):
            completed = "Completed"
            value = ev.true_value
            if not consistent:
                other = "In Progress" if t == "action_status" else "In progress"
                value, error = (other, "wrong_status") if value == completed else (completed, "premature_completion")
            key = "action" if t == "action_status" else "task"
            return {key: ev.fill[key], "status": rng.choice(vocab[t][value])}, value, error

        if t == "action_owner":
            value = ev.true_value
            if not consistent:
                value, error = rng.choice([o for o in ev.extra["owners"] if o != ev.true_value]), "wrong_owner"
            return {"action": ev.fill["action"], "owner": value}, value, error
        raise ValueError(t)


# ---------------------------------------------------------------- the set

def plan_reports(projects: list[Project], cfg: dict, rng: random.Random) -> list[Project]:
    """Which project each report is about: action and task projects first, the rest drawn at random."""
    with_actions = [p for p in projects if "action_status" in p.options()]
    with_tasks = [p for p in projects if p.tasks and p not in with_actions]
    planned = [p for p in with_actions for _ in range(cfg["reports_per_action_project"])] + with_tasks
    rest = [p for p in projects if p not in with_actions and p not in with_tasks and len(p.options()) >= 4]
    rng.shuffle(rest)
    planned += rest[:cfg["reports"] - len(planned)]
    if len(planned) != cfg["reports"]:
        raise ValueError(f"only {len(planned)} reports can be built, {cfg['reports']} asked")
    rng.shuffle(planned)
    return planned


def build(folder: Path | None = None) -> tuple[dict[str, str], list[dict], list[dict]]:
    """(report file -> text, claim rows, task rows). Writes nothing."""
    folder = folder or data.data_dir()
    cfg = settings()["dev"]
    with open(TEMPLATES_FILE, encoding="utf-8") as handle:
        vocab = yaml.safe_load(handle)
    rng = random.Random(cfg["seed"])
    projects = load_projects(folder)
    portfolio = build_portfolio(projects, vocab, cfg, rng)
    writer = Writer(vocab, cfg, rng)
    type_count: dict[str, int] = {t: 0 for t in vocab["templates"]}
    used: set[str] = set()                             # evidence refs already claimed, set-wide
    reports, rows = {}, []
    planned = plan_reports(projects, cfg, rng)
    options_of = [p.options() for p in planned]
    n_checkable = cfg["per_report"]["consistent"] + cfg["per_report"]["contradicting"]
    checkable_types = [t for t in vocab["templates"] if t != "none"]
    quota = len(planned) * n_checkable / len(checkable_types)      # an even spread over the ten types
    label_gap = dict.fromkeys(checkable_types, 0)                 # consistent minus contradicting, by type

    for n, (project, options) in enumerate(zip(planned, options_of, strict=True), start=1):
        # Slot by slot, the most urgent type: what it still lacks, over the reports left that can carry it.
        # At most two claims of one type per report.
        types: list[str] = []
        left = {t: sum(t in o for o in options_of[n - 1:]) for t in checkable_types}
        for _ in range(n_checkable):
            free = [t for t in checkable_types if t in options and types.count(t) < 2
                    and sum(e.evidence_ref not in used for e in options[t]) > types.count(t)]
            urgency = {t: ((quota - type_count[t] - types.count(t)) / left[t], rng.random()) for t in free}
            types.append(max(free, key=urgency.__getitem__))
        # Contradicting goes to the slots whose type has had the most consistent claims so far.
        order = sorted(range(n_checkable), key=lambda i: (label_gap[types[i]], rng.random()), reverse=True)
        labels = [""] * n_checkable
        for rank, i in enumerate(order):
            labels[i] = "contradicting" if rank < cfg["per_report"]["contradicting"] else "consistent"
            label_gap[types[i]] += -1 if labels[i] == "contradicting" else 1
        report_file = f"reports/d{n:02d}.txt"
        claims = []
        for claim_type, label in zip(types, labels, strict=True):
            ev = rng.choice([e for e in options[claim_type] if e.evidence_ref not in used])
            used.add(ev.evidence_ref)
            type_count[claim_type] += 1
            template = rng.choice(vocab["templates"][claim_type])
            fill, value, error = writer.claim(ev, label)
            claims.append({"claim_type": claim_type, "label": label, "text": template["text"].format(**fill),
                           "claimed_value": value, "true_value": ev.true_value, "evidence_file": ev.evidence_file,
                           "evidence_ref": ev.evidence_ref, "error_type": error, "template_id": template["id"],
                           "value_text": fill[VALUE_FIELD[claim_type]]})
        for _ in range(cfg["per_report"]["not_enough_evidence"]):
            template = rng.choice(vocab["templates"]["none"])
            type_count["none"] += 1
            text = template["text"].format(n=writer.digits(str(rng.randint(2, 12))))
            claims.append({"claim_type": "none", "label": "not_enough_evidence", "text": text, "claimed_value": "",
                           "true_value": "", "evidence_file": "", "evidence_ref": "", "error_type": "",
                           "template_id": template["id"], "value_text": ""})
        rng.shuffle(claims)
        texts = [c["text"] for c in claims]
        if len(set(texts)) != len(texts):
            raise ValueError(f"{report_file}: two claims share a sentence")
        header = [vocab["header"].format(project_name=project.name, project_id=project.project_id),
                  vocab["header_date"].format(date=format_date_long(date.fromisoformat(project.report["report_date"])))]
        body = [" ".join(texts[:3]), " ".join(texts[3:])]
        reports[report_file] = "\n".join(header) + "\n\n" + "\n\n".join(body) + "\n\n" + vocab["closing_line"] + "\n"
        for k, c in enumerate(claims, start=1):
            rows.append({"claim_id": f"d{n:02d}-c{k}", "report_file": report_file, "project_id": project.project_id,
                         "claim_text_ar": c["text"], "claim_type": c["claim_type"], "claimed_value": c["claimed_value"],
                         "label": c["label"], "true_value": c["true_value"], "evidence_file": c["evidence_file"],
                         "evidence_ref": c["evidence_ref"], "error_type": c["error_type"], "checked_by": "",
                         "template_id": c["template_id"], "value_text": c["value_text"]})
    return reports, rows, portfolio


def write_csv(path: Path, columns, rows: list[dict]):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=columns)
        out.writeheader()
        out.writerows(rows)


def main(out_dir: Path = DEV_DIR) -> None:
    reports, rows, portfolio = build()
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    for old in (out_dir / "reports").glob("d*.txt"):
        old.unlink()
    for name, text in reports.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    write_csv(out_dir / "dev_claims.csv", CLAIM_COLUMNS, rows)
    write_csv(out_dir / "dev_portfolio.csv", PORTFOLIO_COLUMNS, portfolio)
    print(f"{len(reports)} reports, {len(rows)} claims, {len(portfolio)} tasks -> {out_dir}")


if __name__ == "__main__":
    main()
