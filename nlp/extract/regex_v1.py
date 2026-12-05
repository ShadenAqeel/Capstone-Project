"""regex-v1: the extraction baseline (SPEC step 2). Keyword rules, then the shared value parsers.

Every sentence of the text becomes one claim. Its type comes from the first rule that fits, in this order:
an action-plan item (owner or status), a task (finish date or status), an indicator, a rating, a closing date
(original or in force), a disbursed percentage or amount; any other sentence is type "none". The keywords are in
nlp/config/extraction_rules.yaml. The value is read by nlp.extract.common.parse_value; names inside «quotes»
are left out of the keyword match and of the value, so a number in an action's name is not its value.
"""
import re
from functools import lru_cache

from nlp.extract.common import (
    find_term,
    make_claim,
    parse_value,
    project_of,
    search_form,
    sentences,
    without_quotes,
)
from nlp.settings import config_path, load_yaml, settings
from nlp.textnorm import parse_amount, parse_date, parse_percent

_LATIN_NAME = re.compile(r"[A-Za-z][A-Za-z&.'\-]*(?:\s+[A-Za-z&][A-Za-z&.'\-]*)*")


@lru_cache(maxsize=1)
def rules() -> dict[str, list[str]]:
    raw = load_yaml(config_path(settings()["extraction"]["rules_file"]))
    return {kind: [search_form(w) for w in words] for kind, words in raw.items()}


def has(kind: str, text: str) -> bool:
    return any(word in text for word in rules()[kind])


def classify(sentence: str) -> str:
    bare = without_quotes(sentence)
    t = search_form(bare)
    dated = parse_date(bare, day_first=True) is not None or parse_date(bare) is not None
    if has("action", t):
        return "action_owner" if has("owner", t) else "action_status" if find_term("status", bare) else "none"
    if has("task", t):
        return "task_finish" if dated else "task_status" if find_term("status", bare) else "none"
    if has("indicator", t) and re.search(r"\d", bare.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))):
        return "indicator"
    if has("rating", t) and find_term("rating", sentence):
        return "rating"
    if has("closing", t) and dated:
        return "closing_original" if has("original", t) else "closing"
    if has("disbursement", t):
        if parse_percent(bare) is not None:
            return "pct"
        if parse_amount(bare) is not None:
            return "disbursed"
    return "none"


def value_words(claim_type: str, sentence: str) -> str | None:
    """The part of the sentence the value is read from."""
    bare = without_quotes(sentence)
    if claim_type == "action_owner":
        names = _LATIN_NAME.findall(bare)
        return names[0].strip(" .") if names else None
    return sentence if claim_type == "rating" else bare


def extract(text: str) -> list[dict]:
    project = project_of(text)
    claims = []
    for sentence in sentences(text):
        claim_type = classify(sentence)
        claims.append(make_claim(sentence, claim_type, parse_value(claim_type, value_words(claim_type, sentence), sentence),
                                 project))
    return claims
