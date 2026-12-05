"""What both extractors share: sentences, the project a text names, and a value in its record form.

An extractor decides where a claim is and what type it is. The value is always read here, by code, from the
words of the sentence: numbers and dates by nlp.textnorm, ratings and statuses through nlp/config/terms.yaml.
A value the words do not state is None (never guessed).
"""
import re
from functools import lru_cache

from nlp.schema import CLAIM_TYPES
from nlp.settings import config_path, load_yaml, settings
from nlp.textnorm import normalize_arabic, parse_amount, parse_date, parse_percent, with_number_words

PROJECT_ID = re.compile(r"(?<![A-Za-z0-9])P\d{6}(?!\d)")
ARABIC_LETTER = re.compile(r"[ء-ي]")
QUOTED = re.compile(r"«[^«»]*»|\"[^\"]*\"|“[^”]*”")
_NUMBER = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d|[.,]\d)")
_TERMINAL = ".!?؟"
_OPEN, _CLOSE = "«“", "»”"


def project_of(text: str) -> str | None:
    """The World Bank project ID the text names, when it names exactly one; else None."""
    found = set(PROJECT_ID.findall(text))
    return found.pop() if len(found) == 1 else None


def sentences(text: str) -> list[str]:
    """Sentences ending in . ! ? or ؟, in order, as exact substrings of the text. A line without such an
    ending (a heading, "تاريخ التقرير: ...") is no sentence. Never split inside «quoted names» or a number."""
    out = []
    for line in text.splitlines():
        depth, start = 0, 0
        for i, ch in enumerate(line):
            if ch in _OPEN:
                depth += 1
            elif ch in _CLOSE:
                depth = max(0, depth - 1)
            elif ch in _TERMINAL and depth == 0 and (i + 1 == len(line) or line[i + 1].isspace()):
                piece = line[start:i + 1].strip()
                if piece:
                    out.append(piece)
                start = i + 1
    return out


def search_form(text: str) -> str:
    return normalize_arabic(text).casefold()


def without_quotes(text: str) -> str:
    return QUOTED.sub(" ", text)


@lru_cache(maxsize=1)
def terms() -> dict[str, list[tuple[str, str]]]:
    """kind -> [(wording, record value)], longest wording first."""
    raw = load_yaml(config_path(settings()["extraction"]["terms_file"]))
    return {kind: sorted(((search_form(w), value) for value, words in table.items() for w in words),
                         key=lambda pair: -len(pair[0]))
            for kind, table in raw.items()}


def find_term(kind: str, text: str) -> str | None:
    """The record value of the first-listed (longest) wording of `kind` found as whole words in the text."""
    t = search_form(text)
    for wording, value in terms()[kind]:
        if re.search(rf"(?<![\wء-ي]){re.escape(wording)}(?![\wء-ي])", t):
            return value
    return None


def first_number(text: str) -> float | None:
    # digits first; numbers in words (textnorm) only when the text writes none in digits ("إجراء واحد" is no value)
    m = _NUMBER.search(normalize_arabic(text)) or _NUMBER.search(with_number_words(text))
    return float(m.group().replace(",", "")) if m else None


def parse_value(claim_type: str, words: str | None, sentence: str):
    """The value of a claim of this type, in its record form, read from `words` (the part of the sentence
    that states it) or from the sentence when no words are given. None when nothing is stated."""
    kind = CLAIM_TYPES[claim_type]
    if kind == "empty":
        return None
    # Without value words, numbers and dates are read outside «quoted names» (a year in an indicator's name is
    # not its value); ratings and statuses from the whole sentence, since they may be quoted.
    if words and words.strip():
        text = words
    else:
        text = without_quotes(sentence) if kind in ("number", "date") else sentence
    day_first = True if ARABIC_LETTER.search(sentence) else None
    if claim_type == "disbursed":
        return parse_amount(text)
    if claim_type == "pct":
        return parse_percent(text)
    if claim_type == "indicator":
        return parse_percent(text) if parse_percent(text) is not None else first_number(text)
    if kind == "date":
        found = parse_date(text, day_first=day_first)
        return found.isoformat() if found else None
    if claim_type == "rating":
        return find_term("rating", text)
    if claim_type in ("action_status", "task_status"):
        return find_term("status", text)
    if claim_type == "action_owner":
        return " ".join(words.split()) if words and words.strip() else None
    raise ValueError(claim_type)


def make_claim(sentence: str, claim_type: str, value, project: str | None) -> dict:
    return {"claim": sentence, "project": project, "type": claim_type, "value": value, "date": None}
