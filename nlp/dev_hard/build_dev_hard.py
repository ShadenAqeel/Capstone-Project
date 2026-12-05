"""Build the hard development set: the development claims rewritten freely by Claude Sonnet, plus 10 claims about
items the records do not hold.

    python -m nlp.dev_hard.build_dev_hard

Why: on nlp/dev/ every method scores near 100/100, because the reports were written from the same templates the
methods were built next to. This set keeps every claim's project, type, value and label, and changes only how
the sentence says it: other wording and word order, numbers and dates in another written form, item names
shortened or described instead of quoted exactly.

Steps
1. Start from nlp/dev/dev_claims.csv and its reports, plus the 10 claims of nlp/dev_hard/extra.yaml (type never
   none, label not_enough_evidence; checked here that no record of the project names the item).
2. One request per report to dev_hard.model (nlp/config/settings.yaml) with the prompt in nlp/prompts/. Answers
   are cached by the LLM client and kept in nlp/dev_hard/rewrites.json, which is committed, so the set rebuilds
   without a key or a call. The build stops before a call that could take its own spend past dev_hard.budget_usd.
3. Check each rewrite by code. A rewrite is dropped, and counted by reason, when it is missing, is not one
   sentence, repeats the original, or does not state the claim's value in a form nlp.textnorm (and the rating and
   status wordings of nlp/config/terms.yaml) reads back as exactly that value, numbers at the original's
   precision. An owner must appear as written. Not checked by code: that a rating still names its kind, an
   indicator its field, a closing date original or revised, an item description its item, and that an added
   claim's Arabic rewrite does not describe an item the records hold (the check runs on the English name).
4. Rebuild each report: the original text with every sentence replaced by its rewrite (a dropped claim's sentence
   is removed); the added claim goes at the end of the body. Header and closing line stay, so the report still
   names its project.

Writes nlp/dev_hard/reports/dNN.txt and nlp/dev_hard/dev_claims.csv (the columns of nlp/dev/dev_claims.csv;
template_id is the original claim's template, "extra" for the added ones), and
nlp/results/step3b_dev_hard_summary.json.
"""
import json
from collections import Counter
from datetime import date

import yaml

from nlp import data
from nlp.dev.build_dev import CLAIM_COLUMNS, write_csv
from nlp.extract.common import find_term, search_form, sentences
from nlp.llm.client import LLMOutputError, LLMRequest, get_client, parse_json
from nlp.schema import CLAIM_TYPES, normalize_value
from nlp.settings import NLP_ROOT, config_path, load_yaml, settings
from nlp.textnorm import numbers_written, parse_amount, parse_date, parse_percent

DEV_DIR = NLP_ROOT / "dev"
HARD_DIR = NLP_ROOT / "dev_hard"
REWRITES = HARD_DIR / "rewrites.json"
SUMMARY = NLP_ROOT / "results" / "step3b_dev_hard_summary.json"
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "sentence": {"type": "string"}, "value_text": {"type": "string"}},
        "required": ["id", "sentence", "value_text"],
        "additionalProperties": False,
    }}},
    "required": ["claims"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- the claims to rewrite

def extra_rows() -> list[dict]:
    """The added claims, as dev_claims.csv rows, after checking that the project's records do not hold the item."""
    spec = load_yaml(config_path(settings()["dev_hard"]["extra_file"]))["claims"]
    originals = data.read_csv(DEV_DIR / "dev_claims.csv")
    project_of = {r["report_file"]: r["project_id"] for r in originals}
    facts = data.read_csv(data.data_dir() / "facts.csv")
    tasks = data.read_csv(DEV_DIR / "dev_portfolio.csv")
    rows = []
    for k, c in enumerate(spec, start=1):
        project = project_of[c["report"]]
        held = [f["item"] for f in facts if f["project_id"] == project and f["section"] in ("indicator", "action_plan")]
        held += [t[n] for t in tasks if t["project_id"] == project for n in ("task_name", "task_name_ar")]
        names = [search_form(c["item"])] + ([search_form(c["item_ar"])] if c.get("item_ar") else [])
        for name in names:
            clash = [h for h in held if h.strip() and (name in search_form(h) or search_form(h) in name)]
            if clash:
                raise ValueError(f"extra claim {k}: the records of {project} hold {clash[0]!r}")
        text = c["text"].format(item=c["item"], item_ar=c.get("item_ar", ""), value=c["value"])
        number = c["report"].split("/")[-1][1:3]
        rows.append({"claim_id": f"d{number}-x1", "report_file": c["report"], "project_id": project,
                     "claim_text_ar": text, "claim_type": c["type"], "claimed_value": c["value"],
                     "label": "not_enough_evidence", "true_value": "", "evidence_file": "", "evidence_ref": "",
                     "error_type": "not_in_records", "checked_by": "", "template_id": "extra", "value_text": ""})
    return rows


def base_rows() -> list[dict]:
    rows = data.read_csv(DEV_DIR / "dev_claims.csv") + extra_rows()
    return sorted(rows, key=lambda r: (r["report_file"], r["claim_id"]))


# ---------------------------------------------------------------- asking the model

def build_user_message(header: str, rows: list[dict]) -> str:
    claims = [{"id": r["claim_id"], "type": r["claim_type"], "sentence": r["claim_text_ar"],
               "value": r["claimed_value"] or None} for r in rows]
    return (f"Report header:\n{header}\n\nClaims to rewrite (JSON):\n"
            + json.dumps(claims, ensure_ascii=False, indent=1))


def ask(rows_by_report: dict[str, list[dict]]) -> dict:
    """claim_id -> {sentence, value_text}: kept answers from rewrites.json, new ones asked of the model."""
    stored = json.loads(REWRITES.read_text(encoding="utf-8")) if REWRITES.exists() else {"claims": {}, "calls": []}
    cfg = settings()["dev_hard"]
    system = config_path(cfg["prompt_file"]).read_text(encoding="utf-8")
    client = None
    spent = sum(c["cost_usd"] for c in stored["calls"])
    for report_file, rows in sorted(rows_by_report.items()):
        if all(r["claim_id"] in stored["claims"] for r in rows):
            continue
        client = client or get_client()
        header = (DEV_DIR / report_file).read_text(encoding="utf-8").splitlines()[0]
        request = LLMRequest(model=cfg["model"], system=system, user=build_user_message(header, rows),
                             json_schema=OUTPUT_SCHEMA, max_tokens=cfg["max_tokens"], effort=cfg["effort"])
        worst = client._cost(request.model, len(request.system) + len(request.user), request.max_tokens)
        if spent + worst > cfg["budget_usd"]:
            raise SystemExit(f"stopped before {report_file}: spent {spent:.4f} USD, the next call could cost "
                             f"{worst:.4f}, budget {cfg['budget_usd']}")
        answer = client.complete(request)
        spent += answer.cost_usd if not answer.cached else 0.0
        stored["calls"].append({"report_file": report_file, "model": request.model, "cached": answer.cached,
                                "input_tokens": answer.input_tokens, "output_tokens": answer.output_tokens,
                                "cost_usd": 0.0 if answer.cached else answer.cost_usd, "stop_reason": answer.stop_reason})
        try:
            items = parse_json(answer)["claims"]
        except (LLMOutputError, KeyError, TypeError):
            items = []
        wanted = {r["claim_id"] for r in rows}
        for item in items:
            if item.get("id") in wanted and item["id"] not in stored["claims"]:
                stored["claims"][item["id"]] = {"sentence": item["sentence"].strip(), "value_text": item["value_text"]}
        for claim_id in wanted - set(stored["claims"]):
            stored["claims"][claim_id] = None            # asked, not answered: dropped, never asked again
        REWRITES.write_text(json.dumps(stored, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return stored


# ---------------------------------------------------------------- checking a rewrite

def decimals(number: str) -> int:
    number = number.replace(",", "").strip()
    return len(number.split(".")[1]) if "." in number else 0


def states_value(claim_type: str, value, sentence: str, places: int | None = None) -> bool:
    """Does the sentence state exactly this value, in a form our parsers read? A number must also be written
    with `places` decimals (the original's precision: 2.3 may not become 2.30), since the verifier rounds the
    record to the precision the claim writes. An indicator's number may stand anywhere in the sentence."""
    if claim_type == "none":
        return True
    if claim_type in ("disbursed", "pct", "indicator"):
        written = [n for n in numbers_written(sentence) if float(n) == value]
        if not written or (places is not None and all(decimals(n) != places for n in written)):
            return False
        if claim_type == "disbursed":
            return parse_amount(sentence) == value
        if claim_type == "pct":
            return parse_percent(sentence) == value
        return True
    if claim_type in ("closing", "closing_original", "task_finish"):
        found = {parse_date(sentence, day_first=True), parse_date(sentence)}
        return date.fromisoformat(value) in found
    if claim_type in ("rating", "action_status", "task_status"):      # text values are compared casefolded
        found = find_term("rating" if claim_type == "rating" else "status", sentence)
        return found is not None and found.casefold() == str(value).casefold()
    if claim_type == "action_owner":
        return search_form(value) in search_form(sentence)
    raise ValueError(claim_type)


def check(row: dict, rewrite: dict | None) -> str:
    """'' when the rewrite is kept, else why it is dropped."""
    if not rewrite or not rewrite.get("sentence"):
        return "no rewrite returned"
    sentence = rewrite["sentence"]
    if sentences(sentence) != [sentence]:
        return "not one sentence"
    if search_form(sentence) == search_form(row["claim_text_ar"]):
        return "same as the original"
    value = normalize_value(row["claim_type"], row["claimed_value"])
    if not states_value(row["claim_type"], value, sentence, decimals(row["claimed_value"] or "0")):
        return "value not readable as stated"
    return ""


# ---------------------------------------------------------------- the set

def build() -> tuple[dict[str, str], list[dict], dict]:
    rows = base_rows()
    by_report: dict[str, list[dict]] = {}
    for r in rows:
        by_report.setdefault(r["report_file"], []).append(r)
    stored = ask(by_report)
    closing = yaml.safe_load((DEV_DIR / "templates.yaml").read_text(encoding="utf-8"))["closing_line"]

    reports, kept, dropped = {}, [], []
    for report_file, report_rows in sorted(by_report.items()):
        text = (DEV_DIR / report_file).read_text(encoding="utf-8")
        added = []
        for r in report_rows:
            rewrite = stored["claims"].get(r["claim_id"])
            why = check(r, rewrite)
            original_in_text = r["template_id"] != "extra"
            if not why and (rewrite["sentence"] in text or any(rewrite["sentence"] == k["claim_text_ar"] for k in kept)):
                why = "repeats other text of the report"
            if why:
                dropped.append({"claim_id": r["claim_id"], "claim_type": r["claim_type"], "label": r["label"],
                                "reason": why, "rewrite": (rewrite or {}).get("sentence")})
                if original_in_text:
                    text = text.replace(r["claim_text_ar"] + " ", "", 1).replace(" " + r["claim_text_ar"], "", 1)
                    text = text.replace(r["claim_text_ar"], "", 1)
                continue
            value_text = rewrite.get("value_text") or ""
            new = {**r, "claim_text_ar": rewrite["sentence"],
                   "value_text": value_text if value_text and value_text in rewrite["sentence"] else ""}
            if original_in_text:
                text = text.replace(r["claim_text_ar"], rewrite["sentence"], 1)
            else:
                added.append(rewrite["sentence"])
            kept.append(new)
        if added:
            text = text.replace("\n\n" + closing, " " + " ".join(added) + "\n\n" + closing, 1)
        reports[report_file] = "\n".join(line.strip() for line in text.splitlines()) + "\n"

    for r in kept:                                         # every kept sentence is found once in its report
        assert reports[r["report_file"]].count(r["claim_text_ar"]) == 1, r["claim_id"]
        assert r["claim_text_ar"] in sentences(reports[r["report_file"]]), r["claim_id"]
    summary = {
        "what": "hard development set: development claims rewritten by dev_hard.model, plus 10 claims about items "
                "the records do not hold",
        "model": settings()["dev_hard"]["model"],
        "claims_in": len(rows), "original_claims": sum(r["template_id"] != "extra" for r in rows),
        "added_claims": sum(r["template_id"] == "extra" for r in rows),
        "kept": len(kept), "dropped": len(dropped),
        "dropped_by_reason": dict(Counter(d["reason"] for d in dropped)),
        "dropped_by_type": dict(sorted(Counter(d["claim_type"] for d in dropped).items())),
        "dropped_by_value_kind": dict(sorted(Counter(
            "repeat" if d["reason"].startswith("repeats") else
            {"number": "number", "date": "date"}.get(CLAIM_TYPES[d["claim_type"]], "rating or status wording")
            for d in dropped).items())),
        "kept_by_label": dict(sorted(Counter(r["label"] for r in kept).items())),
        "kept_by_type": dict(sorted(Counter(r["claim_type"] for r in kept).items())),
        "kept_added_claims": sum(r["template_id"] == "extra" for r in kept),
        "calls": len(stored["calls"]), "cost_usd": round(sum(c["cost_usd"] for c in stored["calls"]), 6),
        "dropped_claims": dropped,
    }
    return reports, sorted(kept, key=lambda r: (r["report_file"], r["claim_id"])), summary


def main() -> None:
    reports, rows, summary = build()
    (HARD_DIR / "reports").mkdir(parents=True, exist_ok=True)
    for old in (HARD_DIR / "reports").glob("d*.txt"):
        old.unlink()
    for name, text in reports.items():
        (HARD_DIR / name).write_text(text, encoding="utf-8")
    write_csv(HARD_DIR / "dev_claims.csv", CLAIM_COLUMNS, rows)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "dropped_claims"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
