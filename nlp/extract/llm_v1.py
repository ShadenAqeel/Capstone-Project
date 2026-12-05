"""llm-v1: claim extraction with Claude Haiku and a fixed JSON format (SPEC step 2). Same signature as regex-v1.

The model does three things only: it copies each claim's sentence, names its type, and copies the words that
state the value (value_text). The value itself is read from those words by our code (nlp.extract.common), the
project from the text's project ID; the model produces no number, date, ID or record value.

Few-shot examples are development reports (nlp/dev/) with their dev-only sentences taken out, never the report
being processed and never one about a project the processed text names, chosen by a stable rotation over the text
so a run is reproducible.

Every answer is checked: a sentence that is not in the text is dropped, and value_text that is not in its
sentence is ignored; when
value_text gives no value (a number copied without its currency or % sign), the value is read from the sentence. The counts are kept in run_stats().
"""
import hashlib
import json
import re
from functools import lru_cache

import yaml

from nlp.data import read_csv
from nlp.extract.common import make_claim, parse_value, project_of
from nlp.llm.client import LLMOutputError, get_client, make_request, parse_json
from nlp.schema import CLAIM_TYPES
from nlp.settings import NLP_ROOT, config_path, settings

DEV_DIR = NLP_ROOT / "dev"
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "sentence": {"type": "string"},
            "type": {"type": "string", "enum": list(CLAIM_TYPES)},
            "value_text": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": ["sentence", "type", "value_text"],
        "additionalProperties": False,
    }}},
    "required": ["claims"],
    "additionalProperties": False,
}

_stats = {"reports": 0, "served_from_cache": 0, "claims_returned": 0, "dropped_not_in_text_or_repeated": 0,
          "value_text_not_in_sentence": 0, "value_read_from_sentence": 0, "answers_not_json": 0, "input_tokens": 0, "output_tokens": 0,
          "cost_usd_when_called": 0.0}


def run_stats() -> dict:
    return dict(_stats)


@lru_cache(maxsize=1)
def examples() -> list[tuple[str, str, str]]:
    """(project ID, report text, expected answer as JSON) for every development report, in file order.

    A claim written with a dev-only template is removed from the example, from its text and from its answer, so
    the dev-only wordings stay unseen and their score measures phrasing the model was not shown (SPEC step 1).
    """
    templates = yaml.safe_load((DEV_DIR / "templates.yaml").read_text(encoding="utf-8"))["templates"]
    dev_only = {w["id"] for wordings in templates.values() for w in wordings if w.get("dev_only")}
    by_report: dict[str, list[dict]] = {}
    for row in read_csv(DEV_DIR / "dev_claims.csv"):
        by_report.setdefault(row["report_file"], []).append(row)
    out = []
    for report_file, rows in sorted(by_report.items()):
        text = (DEV_DIR / report_file).read_text(encoding="utf-8")
        for row in rows:
            if row["template_id"] in dev_only:
                text = re.sub(re.escape(row["claim_text_ar"]) + r" ?", "", text, count=1)
        text = re.sub(r" +\n", "\n", text)
        kept = sorted((r for r in rows if r["template_id"] not in dev_only), key=lambda r: text.index(r["claim_text_ar"]))
        answer = {"claims": [{"sentence": r["claim_text_ar"], "type": r["claim_type"],
                              "value_text": r["value_text"] or None} for r in kept]}
        out.append((rows[0]["project_id"], text, json.dumps(answer, ensure_ascii=False, indent=1)))
    return out


def pick_examples(text: str, k: int) -> list[tuple[str, str, str]]:
    """k development reports other than this one and about other projects, by a rotation keyed on the text."""
    eligible = [e for e in examples() if e[1].strip() != text.strip() and e[0] not in text]
    if not eligible:
        return []
    start = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % len(eligible)
    return [eligible[(start + i) % len(eligible)] for i in range(min(k, len(eligible)))]


def build_user_message(text: str, shots: list[tuple[str, str, str]]) -> str:
    parts = [f"Example report {i}:\n<report>\n{report}\n</report>\nAnswer:\n{answer}\n"
             for i, (_, report, answer) in enumerate(shots, start=1)]
    parts.append(f"Report to process:\n<report>\n{text}\n</report>")
    return "\n".join(parts)


@lru_cache(maxsize=1)
def system_prompt() -> str:
    path = config_path(settings()["extraction"]["llm"]["prompt_file"])
    return path.read_text(encoding="utf-8")


def extract(text: str) -> list[dict]:
    shots = pick_examples(text, settings()["extraction"]["llm"]["few_shot"])
    request = make_request(system_prompt(), build_user_message(text, shots), OUTPUT_SCHEMA)
    answer = get_client().complete(request)
    _stats["reports"] += 1
    _stats["served_from_cache"] += answer.cached
    _stats["input_tokens"] += answer.input_tokens
    _stats["output_tokens"] += answer.output_tokens
    _stats["cost_usd_when_called"] += answer.cost_usd
    try:
        items = parse_json(answer)["claims"]
    except (LLMOutputError, KeyError, TypeError):
        _stats["answers_not_json"] += 1
        return []

    project = project_of(text)
    claims, seen = [], set()
    for item in items:
        _stats["claims_returned"] += 1
        sentence = (item.get("sentence") or "").strip()
        if not sentence or sentence not in text or sentence in seen:
            _stats["dropped_not_in_text_or_repeated"] += 1
            continue
        seen.add(sentence)
        words = item.get("value_text")
        if words and words not in sentence:
            _stats["value_text_not_in_sentence"] += 1
            words = None
        claim_type = item["type"]
        value = parse_value(claim_type, words, sentence)
        if value is None and words:
            # value_text without its unit ("3.80" for "3.80 مليون دولار") gives no value: the sentence is read instead
            value = parse_value(claim_type, None, sentence)
            _stats["value_read_from_sentence"] += value is not None
        claims.append(make_claim(sentence, claim_type, value, project))
    return claims


if __name__ == "__main__":
    import sys
    with open(sys.argv[1], encoding="utf-8") as handle:
        print(json.dumps(extract(handle.read()), ensure_ascii=False, indent=1))
