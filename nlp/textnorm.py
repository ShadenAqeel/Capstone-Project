"""One normalizer, and parsers for amounts, percentages and dates in Arabic and English.

Ported from the archived PF-A repository (tag pfa-archive, src/pmo_nlp/textnorm.py): normalize_arabic,
normalize_with_offsets, the Arabic month names and the day-first date patterns. Changed: amounts are
read in millions of any currency (PF-A read riyals), and English forms are added, as World Bank reports
write them: "US$ 17.35 million", "61.25 percent", "15-Mar-2031", "March 15, 2031".

Nothing here drops or changes a digit (Arabic-Indic digits become ASCII digits, one for one), and nothing
guesses: a month without a day is not a date, a number without a currency is not an amount, an
ambiguous separator or an all-numeric date whose order is not known gives None. Month names, currency words and number words are language constants, not data.
"""
import re
from datetime import date

ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")   # tashkeel and Quranic marks
_LETTERS = str.maketrans({"إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})


def normalize_arabic(text: str) -> str:
    """Search form of a text: digits to ASCII, no tashkeel or tatweel, one alef, ى→ي, ة→ه,
    ؤ→و, ئ→ي, whitespace collapsed. Keep the original for display and character positions."""
    t = text.translate(ARABIC_INDIC)
    t = DIACRITICS.sub("", t).replace("ـ", "")
    t = t.translate(_LETTERS)
    return re.sub(r"\s+", " ", t).strip()


def normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """normalize_arabic(text), plus for each normalized character its position in `text`.

    Normalizing removes characters and collapses whitespace, so positions in the normalized
    text are not positions in the original; this map converts them back.
    """
    chars: list[str] = []
    back: list[int] = []
    for i, ch in enumerate(text):
        if DIACRITICS.match(ch) or ch == "ـ":
            continue
        ch = ch.translate(ARABIC_INDIC).translate(_LETTERS)
        if ch.isspace():
            if not chars or chars[-1] == " ":
                continue
            ch = " "
        chars.append(ch)
        back.append(i)
    if chars and chars[-1] == " ":
        chars.pop()
        back.pop()
    return "".join(chars), back


# Arabic decimal mark ٫, thousands mark ٬ and percent sign ٪; the Arabic comma between digit groups.
_ARABIC_SEPARATORS = str.maketrans({"٫": ".", "٬": ",", "٪": "%"})
_ARABIC_COMMA_IN_NUMBER = re.compile(r"(?<=\d)،(?=\d{3}(?!\d))")


# ---------------------------------------------------------------- numbers written in words
# Cardinal numbers of Modern Standard Arabic, in search form (normalize_arabic: أ→ا, ة→ه, ى→ي, ئ→ي), in the
# nominative, accusative/genitive and construct forms and both genders. A number word may carry the
# conjunction و ("وأربعون"). Words with the article (الثلاثين) are ordinals or nouns, never read here.
_UNITS = {
    "صفر": 0, "واحد": 1, "واحده": 1, "واحدا": 1, "اثنان": 2, "اثنين": 2, "اثنتان": 2, "اثنتين": 2,
    "ثلاث": 3, "ثلاثه": 3, "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5, "ست": 6, "سته": 6, "سبع": 7, "سبعه": 7,
    "ثمان": 8, "ثماني": 8, "ثمانيه": 8, "تسع": 9, "تسعه": 9,
    # accusative with tanween, as with a feminine counted noun ("خمسًا وعشرين"): the tashkeel is gone, the alef stays
    "ثلاثا": 3, "اربعا": 4, "خمسا": 5, "ستا": 6, "سبعا": 7, "ثمانيا": 8, "تسعا": 9,
}
_TEN = {"عشر", "عشره", "عشرا"}               # ten, and the second word of 11-19 ("خمسه عشر")
_ELEVEN_TWELVE = {"احد عشر": 11, "احدي عشره": 11, "اثنا عشر": 12, "اثني عشر": 12,
                  "اثنتا عشره": 12, "اثنتي عشره": 12}
_TENS = {stem + ending: value for value, stem in ((20, "عشر"), (30, "ثلاث"), (40, "اربع"), (50, "خمس"), (60, "ست"),
                                                  (70, "سبع"), (80, "ثمان"), (90, "تسع"))
         for ending in ("ون", "ين")}
_HUNDRED = {"مايه", "ميه"}                    # مائة / مئة, also after a separate unit ("ثلاث مائة")
_HUNDREDS = {"مايتان": 200, "مايتين": 200, "مايتا": 200, "مايتي": 200, "ميتان": 200, "ميتين": 200, "ميتا": 200,
             "ميتي": 200,
             **{unit + h: value * 100 for unit, value in (("ثلاث", 3), ("اربع", 4), ("خمس", 5), ("ست", 6), ("سبع", 7),
                                                         ("ثمان", 8), ("ثماني", 8), ("تسع", 9)) for h in _HUNDRED}}
# 0: times the number before. "الفا" and "مليونا" are read only after a number ("عشرون ألفاً", the accusative
# after 11-99): alone, without tashkeel, they are either one (ألفاً) or the construct dual (ألفا, two).
_THOUSAND = {"الف": 1, "الفان": 2, "الفين": 2, "الفي": 2, "الاف": 0, "الفا": 0}
_MILLION = {"مليون": 1, "مليونان": 2, "مليونين": 2, "مليوني": 2, "ملايين": 0, "مليونا": 0}
_BILLION = {"مليار": 1, "ملياران": 2, "مليارين": 2, "مليارا": 0, "مليارات": 0}
_AFTER_A_NUMBER_ONLY = {"الفا", "مليونا", "مليارا"}
_NUMBER_WORDS = {**dict.fromkeys(_UNITS), **dict.fromkeys(_TEN), **dict.fromkeys(_ELEVEN_TWELVE), **dict.fromkeys(_TENS),
                 **dict.fromkeys(_HUNDRED), **dict.fromkeys(_HUNDREDS), **dict.fromkeys(_THOUSAND),
                 **dict.fromkeys(_MILLION), **dict.fromkeys(_BILLION)}
_SCALE_WORDS = set(_THOUSAND) | set(_MILLION) | set(_BILLION)
_SCALE_OF = {**dict.fromkeys(_THOUSAND, 1000), **dict.fromkeys(_MILLION, 1_000_000), **dict.fromkeys(_BILLION, 1_000_000_000)}
_TIMES_OF = {**_THOUSAND, **_MILLION, **_BILLION}


def _word(words) -> str:
    return r"(?<![ء-ي])و?(?:" + "|".join(sorted(map(re.escape, words), key=len, reverse=True)) + r")(?![ء-ي])"


_INTEGER_WORDS = _word(_NUMBER_WORDS)
_FIRST_WORD = _word(set(_NUMBER_WORDS) - _AFTER_A_NUMBER_ONLY)
_DECIMAL_WORDS = _word(set(_NUMBER_WORDS) - _SCALE_WORDS)
_WORDS_NUMBER = re.compile(rf"(?P<int>{_FIRST_WORD}(?:\s+{_INTEGER_WORDS})*)"
                           rf"(?:\s+فاصله\s+(?P<dec>{_DECIMAL_WORDS}(?:\s+{_DECIMAL_WORDS})*)"
                           rf"(?P<scale>\s+{_word(_SCALE_WORDS)})?)?")       # "سبعه فاصله اثنان مليون": 7.2 مليون
_TOKEN = re.compile("و?(?:" + "|".join(sorted(map(re.escape, _ELEVEN_TWELVE), key=len, reverse=True)) + r")|\S+")


# The first word of an ordinal 11-19 ("الخامس عشر", "حادي عشر"); its عشر is not the cardinal ten.
_ORDINAL_UNIT_BEFORE = (r"(?<![ء-ي])(?:ال)?(?:حادي|ثاني|ثالث|رابع|خامس|سادس|سابع|ثامن|تاسع)ه?\s+$")


def _words_value(words: str) -> int | None:
    """The integer that a run of cardinal number words states ("ثلاثه الاف وخمسمايه" gives 3500), or None."""
    total, current, after_unit = 0, 0, False
    for token in _TOKEN.findall(words):
        waw = token.startswith("و") and token[1:] in _NUMBER_WORDS and token not in _NUMBER_WORDS
        word = token[1:] if waw else token
        if word in _UNITS:
            current += _UNITS[word]
        elif word in _TEN:
            current += 10                                          # 10, or the ten of 13-19 after a unit
        elif word in _ELEVEN_TWELVE:
            current += _ELEVEN_TWELVE[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word in _HUNDRED:
            current = current * 100 if after_unit and not waw and 0 < current < 10 else current + 100
        elif word in _HUNDREDS:
            current += _HUNDREDS[word]
        elif word in _SCALE_OF:                              # "ثلاثه الاف", "مئه الف", "الفين", "مليونان"
            total += (current or _TIMES_OF[word] or 1) * _SCALE_OF[word]
            current = 0
        else:
            return None
        after_unit = word in _UNITS
    return total + current


def _decimal_digits(words: str) -> str | None:
    """The digits after فاصله. Two or more single digits without و are said one by one ("واحد اثنان" is .12,
    "صفر خمسه" .05); otherwise leading zeros are said one by one and the rest is one number ("خمسه وعشرون" is .25)."""
    tokens = _TOKEN.findall(words)
    if len(tokens) > 1 and all(t in _UNITS for t in tokens):
        return "".join(str(_UNITS[t]) for t in tokens)
    zeros = 0
    while zeros < len(tokens) and tokens[zeros].removeprefix("و") == "صفر":
        zeros += 1
    rest = " ".join(tokens[zeros:])
    value = _words_value(rest) if rest else None
    return "0" * zeros + (str(value) if value is not None else "") or None


def _words_to_digits(t: str) -> str:
    """Numbers written in words, in a text already in search form, rewritten as ASCII digits: "سبعه عشر فاصله
    خمسه" gives "17.5", "ثلاثه ملايين" gives "3000000". A thousand or million word right after digits is a scale
    ("2.3 مليون") and stays a word, as does a plural scale word alone ("آلاف المستفيدين": thousands, no number).
    A singular or dual one alone is a number: "ألف" 1000, "مليونان" 2000000."""
    def replace(m: re.Match) -> str:
        words = m["int"]
        first = _TOKEN.findall(words)[0].removeprefix("و")
        alone = len(_TOKEN.findall(words)) == 1
        if words in _TEN and re.search(_ORDINAL_UNIT_BEFORE, t[:m.start()]):
            return m.group()                         # the second word of an ordinal: "الخامس عشر" is no 10
        if first in _SCALE_WORDS and (re.search(r"\d\s*$", t[:m.start()]) or (alone and first in ("الاف", "ملايين", "مليارات"))):
            return m.group()
        value = _words_value(words)
        if value is None:
            return m.group()
        head = _TOKEN.findall(words)[0]
        prefix = "و" if head.startswith("و") and head not in _NUMBER_WORDS and head[1:] in _NUMBER_WORDS else ""
        number = str(value)
        if m["dec"]:
            digits = _decimal_digits(m["dec"])
            number += "." + digits if digits else ""
            number += m["scale"] or ""
        return prefix + number
    return _WORDS_NUMBER.sub(replace, t)


def with_number_words(text: str) -> str:
    """normalize_arabic(text) with numbers written in words turned into digits."""
    return _words_to_digits(normalize_arabic(text))


def _prepare(text: str) -> str:
    return _ARABIC_COMMA_IN_NUMBER.sub(",", with_number_words(text).translate(_ARABIC_SEPARATORS))


_NUMBER = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_NOT_IN_NUMBER_BEFORE = r"(?<![\d/.,،\-])"          # never start inside a number or a date ("1،5" is not 5)
_NOT_IN_NUMBER_AFTER = r"(?![\d/\-]|[.,،]\d)"       # never stop inside one ("1،5" is not 1)
_NO_LETTER = r"(?![A-Za-zء-ي])"


def _number(text: str) -> float:
    return float(text.replace(",", ""))


# ---------------------------------------------------------------- amounts

_CURRENCY_BEFORE = r"(?:\bUS\s?\$|\b(?:USD|EUR|SAR|JOD|EGP|MAD)(?![A-Za-z])|\$|€)"
_CURRENCY_AFTER = (r"(?:US\s+dollars?|dollars?|USD|EUR|euros?|"
                   r"دولار(?:ا|ات)?(?:\s+امريكي)?|يورو|دينار|ريال(?:ا)?|جنيه|درهم)")
# After digits, a scale word may be plural ("3 ملايين") or accusative ("12 مليونًا", "15 ألفًا", after 11-99), as
# with counts; the dual alone ("مليونا دولار") is read only as number words, where it already means 2.
_SCALES = {"million": 1.0, "mn": 1.0, "m": 1.0, "مليون": 1.0, "ملايين": 1.0, "مليونا": 1.0,
           "billion": 1000.0, "bn": 1000.0, "مليار": 1000.0, "مليارات": 1000.0, "مليارا": 1000.0,
           "thousand": 0.001, "الف": 0.001, "الاف": 0.001, "الفا": 0.001}
_SCALE = "|".join(sorted(map(re.escape, _SCALES), key=len, reverse=True))
_AMOUNT = re.compile(
    rf"(?P<before>{_CURRENCY_BEFORE})?\s*{_NOT_IN_NUMBER_BEFORE}(?P<number>{_NUMBER}){_NOT_IN_NUMBER_AFTER}"
    rf"\s*(?:(?P<scale>{_SCALE}){_NO_LETTER})?"
    # a currency code that is followed by a number belongs to that number ("2024 USD 30 million")
    rf"\s*(?:(?P<after>{_CURRENCY_AFTER}){_NO_LETTER}(?!\s*[\d$€]))?",
    re.IGNORECASE)
# A stated amount of zero, in fixed wordings only: "لا يوجد إنفاق", "لم يتم أي صرف", "nothing has been
# disbursed". "لم يتم صرف كامل المبلغ" (not fully disbursed) or "no disbursement delays" is no zero.
_ZERO_SPEND = re.compile(r"(?:^|(?<=\s))(?:(?:لا يوجد|لا توجد)\s+(?:اي\s+)?|(?:لم يتم|لم يجر)\s+اي\s+)(?:انفاق|صرف)"
                         r"(?!\s+(?:كامل|جميع|كل))"
                         r"|\b(?:nothing|no\s+funds)\s+(?:has|have)\s+been\s+disbursed\b"
                         r"|\bno\s+disbursements?\s+(?:has|have)\s+been\s+made\b", re.IGNORECASE)


def parse_amount(text: str) -> float | None:
    """The first amount the text states, in millions of its currency, or None.

    A number is an amount only with a currency ("US$", "USD", "دولار", ...): "US$ 17.35 million" and
    "17.35 مليون دولار" give 17.35, "US$ 500,000" gives 0.5, "$1.2 billion" gives 1200. "2 million
    beneficiaries" is no amount. "لا يوجد إنفاق" and "nothing has been disbursed" are a stated zero.
    The currency itself is not returned: the records hold one currency per loan.
    """
    t = _prepare(text)
    for m in _AMOUNT.finditer(t):
        scale = (m["scale"] or "").lower()
        if not (m["before"] or m["after"]):
            continue
        number = _number(m["number"])
        value = number * _SCALES[scale] if scale else number / 1_000_000
        return round(value, 9)
    if _ZERO_SPEND.search(t):
        return 0.0
    return None


# ---------------------------------------------------------------- counts

_COUNT_SCALES = {**{w: float(_SCALE_OF[w]) for w in _SCALE_WORDS if _TIMES_OF[w] in (0, 1)},
                 "thousand": 1e3, "million": 1e6, "billion": 1e9}
_COUNT = re.compile(rf"{_NOT_IN_NUMBER_BEFORE}(?P<number>{_NUMBER}){_NOT_IN_NUMBER_AFTER}"
                    rf"(?:\s*(?P<scale>{'|'.join(sorted(_COUNT_SCALES, key=len, reverse=True))}){_NO_LETTER})?",
                    re.IGNORECASE)


def parse_count(text: str) -> float | None:
    """The first number the text states, as a full number: a scale word right after it multiplies it
    ("2.5 مليون" gives 2500000, "40 الف" 40000, "3 مليارات" 3000000000, "7 million" 7000000). Digits first;
    numbers in words only when the text writes none in digits (they are full numbers already: "ثلاثه ملايين").
    For counts (indicators). Amounts are read by parse_amount, in millions."""
    digits = _ARABIC_COMMA_IN_NUMBER.sub(",", normalize_arabic(text).translate(_ARABIC_SEPARATORS))
    m = _COUNT.search(digits) or _COUNT.search(_prepare(text))
    if not m:
        return None
    return round(_number(m["number"]) * _COUNT_SCALES.get((m["scale"] or "").lower(), 1.0), 6)


def counts_written(text: str) -> list[tuple[str, float]]:
    """Every number followed by a count scale word, as written, with its scale: "٢٫٥ مليون" gives
    [("2.5", 1000000.0)]. The verifier uses it for the precision of a count ("12 الف" is written to the thousand).
    Numbers in words count too when their last word is a scale word: "عشرون ألفًا" gives [("20", 1000.0)],
    "ثلاثة ملايين" [("3", 1000000.0)]; "ثلاثة آلاف وخمسمائة" ends in hundreds, so it is written to the unit."""
    digits = _ARABIC_COMMA_IN_NUMBER.sub(",", normalize_arabic(text).translate(_ARABIC_SEPARATORS))
    out = [(m["number"].replace(",", ""), _COUNT_SCALES[m["scale"].lower()]) for m in _COUNT.finditer(digits) if m["scale"]]
    for m in _WORDS_NUMBER.finditer(normalize_arabic(text)):
        tokens = _TOKEN.findall(m["int"])
        last = tokens[-1].removeprefix("و") if tokens[-1] not in _NUMBER_WORDS else tokens[-1]
        if m["dec"] or len(tokens) < 2 or last not in _SCALE_OF or _TIMES_OF[last] not in (0, 1):
            continue                    # "سبعه فاصله اثنان مليون" is read by the decimal rule; a dual alone is a number
        value = _words_value(m["int"])
        if value is not None and value % _SCALE_OF[last] == 0:
            out.append((str(value // _SCALE_OF[last]), float(_SCALE_OF[last])))
    return out


# ---------------------------------------------------------------- percentages

_PERCENT_WORD = r"(?:%|percent\b|per\s*cent\b|في\s*الم(?:اي|ي)ه|بالم(?:اي|ي)ه)"
_PERCENT = re.compile(
    rf"{_NOT_IN_NUMBER_BEFORE}(?P<after>{_NUMBER}){_NOT_IN_NUMBER_AFTER}\s*{_PERCENT_WORD}"
    rf"|%\s*(?P<before>{_NUMBER}){_NOT_IN_NUMBER_AFTER}",       # "%45", as typed in right-to-left text
    re.IGNORECASE)


def parse_percent(text: str) -> float | None:
    """The first percentage the text states, or None: "61%", "61.25 percent", "61 per cent",
    "٦١٪", "%61", "61 في المائة", "61 بالمئة". A number without a percent sign or word is not one."""
    m = _PERCENT.search(_prepare(text))
    return _number(m["after"] or m["before"]) if m else None


# ---------------------------------------------------------------- dates

_AR_MONTHS = {
    # Gregorian month names as written in the Gulf and Egypt (normalized: أ→ا)
    "يناير": 1, "فبراير": 2, "مارس": 3, "ابريل": 4, "مايو": 5, "يونيو": 6, "يونيه": 6,
    "يوليو": 7, "يوليه": 7, "اغسطس": 8, "سبتمبر": 9, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
    # Syriac month names as written in the Levant and Iraq
    "كانون الثاني": 1, "شباط": 2, "اذار": 3, "نيسان": 4, "ايار": 5, "حزيران": 6, "تموز": 7,
    "اب": 8, "ايلول": 9, "تشرين الاول": 10, "تشرين الثاني": 11, "كانون الاول": 12,
    # French-derived names as written in Morocco (and Algeria, Tunisia)
    "ماي": 5, "يوليوز": 7, "غشت": 8, "شتنبر": 9, "نونبر": 11, "دجنبر": 12,
}
_EN_MONTHS = {name: number for number, names in enumerate((
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
    ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sept", "sep"),
    ("october", "oct"), ("november", "nov"), ("december", "dec")), start=1) for name in names}


def _alternation(names) -> str:
    return "|".join(sorted(map(re.escape, names), key=len, reverse=True))


_AR_ONE_MONTH = rf"(?<![ء-ي])(?:{_alternation(_AR_MONTHS)})(?![ء-ي])"
# A month may be given in two conventions at once: "شباط/فبراير", "حزيران (يونيو)". Both must agree.
_AR_MONTH = rf"{_AR_ONE_MONTH}(?:\s*[/(]\s*{_AR_ONE_MONTH}\s*\)?)?"
_ORDINALS = {}
for _value, _masc, _fem in ((1, "الاول", "الاولي"), (2, "الثاني", "الثانيه"), (3, "الثالث", "الثالثه"),
                            (4, "الرابع", "الرابعه"), (5, "الخامس", "الخامسه"), (6, "السادس", "السادسه"),
                            (7, "السابع", "السابعه"), (8, "الثامن", "الثامنه"), (9, "التاسع", "التاسعه")):
    for _form in (_masc, _fem):
        _ORDINALS[_form] = _value
        _ORDINALS[_form[2:]] = _value                                     # without the article: "ثاني", "اول"
        if _value > 1:
            _ORDINALS[f"{_form} عشر"] = _ORDINALS[f"{_form} عشره"] = 10 + _value          # 12-19
            _ORDINALS[f"{_form[2:]} عشر"] = _ORDINALS[f"{_form[2:]} عشره"] = 10 + _value
for _form in ("الحادي", "الحاديه", "حادي", "حاديه"):                     # 11, 21, 31 use حادي
    _ORDINALS[f"{_form} عشر"] = _ORDINALS[f"{_form} عشره"] = 11
for _form, _value in (("العاشر", 10), ("العاشره", 10), ("عاشر", 10), ("عاشره", 10)):
    _ORDINALS[_form] = _value
for _tens, _stem in ((20, "عشر"), (30, "ثلاث")):
    for _ending in ("ون", "ين"):
        _ORDINALS[f"ال{_stem}{_ending}"] = _ORDINALS[f"{_stem}{_ending}"] = _tens
        for _form, _value in list(_ORDINALS.items()):
            if " " not in _form and _value < 10 and (_tens + _value) <= 31:
                _ORDINALS[f"{_form} وال{_stem}{_ending}"] = _ORDINALS[f"{_form} و{_stem}{_ending}"] = _tens + _value
        for _form in ("الحادي", "الحاديه", "حادي", "حاديه"):
            _ORDINALS[f"{_form} وال{_stem}{_ending}"] = _ORDINALS[f"{_form} و{_stem}{_ending}"] = _tens + 1
_ORDINALS = {k: v for k, v in _ORDINALS.items() if v <= 31}
# An ordinal is a day only in front of a month ("الخامس عشر من آذار"); elsewhere ("الربع الثاني") it is left alone.
_ORDINAL_DAY = re.compile(rf"(?<![ء-ي])({_alternation(_ORDINALS)})(?=\s+(?:من\s+)?(?:شهر\s+)?{_AR_MONTH})")
_EN_MONTH = rf"(?:{_alternation(_EN_MONTHS)})\b\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_DATE_PATTERNS = (
    (re.compile(r"(?<![\d\-/])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)"), lambda m: (m[1], m[2], m[3])),
    # 15 مارس 2031; الخامس عشر من شهر آذار/مارس من عام 2031; 15 من شهر مارس سنه 2031 (years in words are digits
    # by now). The day is digits or an ordinal word.
    (re.compile(r"(?<![\d.])(\d{1,2})\s+(?:من\s+)?(?:شهر\s+)?(" + _AR_MONTH + r")"
                r"\s*[,،]?\s+(?:(?:من|في)\s+)?(?:ل?(?:العام|عام|السنه|سنه)\s+)?(\d{4})(?!\d)"),
     lambda m: (m[3], _ar_month(m[2]), m[1])),
    # 15-Mar-2031, 15 March 2031, 15th March, 2031
    (re.compile(rf"(?<!\d){_DAY}[\s\-]+({_EN_MONTH})[\s\-,]+(\d{{4}})(?!\d)", re.IGNORECASE),
     lambda m: (m[3], _EN_MONTHS[m[2].rstrip(".").lower()], m[1])),
    # March 15, 2031, Mar. 15 2031
    (re.compile(rf"\b({_EN_MONTH})\s+{_DAY},?\s+(\d{{4}})(?!\d)", re.IGNORECASE),
     lambda m: (m[3], _EN_MONTHS[m[1].rstrip(".").lower()], m[2])),
)

# The twelve Gregorian names in calendar order, as written (parse_date reads each one back).
GREGORIAN_MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
                    "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")


def _ar_month(text: str) -> int:
    """The month of an Arabic month expression; 0 (no date) when a double form names two different months."""
    names = re.findall(_AR_ONE_MONTH, text)
    months = {_AR_MONTHS[name] for name in names}
    return months.pop() if len(months) == 1 else 0


def _valid(year: int, month: int, day: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def format_date_long(day: date) -> str:
    """A date written with its Arabic month name, day first: read back by parse_date."""
    return f"{day.day} {GREGORIAN_MONTHS[day.month - 1]} {day.year}"


_NUMERIC_DATE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)")


def parse_date(text: str, day_first: bool | None = None) -> date | None:
    """The first full calendar date (day, month and year) the text states, or None.
    A month alone ("في نهاية مارس", "December 2021") is not a date.

    An all-numeric date (15/03/2031) is read in the order the caller knows the text uses: day_first=True
    for Arabic reports, False for month first. With None (not known) it is read only when one order alone
    gives a calendar date (15/03/2031, 03/15/2031); 05/06/2031 then gives None.
    """
    t = _ORDINAL_DAY.sub(lambda m: str(_ORDINALS[m[1]]), normalize_arabic(text))
    t = _words_to_digits(t)                                 # years and cardinal days in words
    found = []
    for m in _NUMERIC_DATE.finditer(t):
        a, b, year = (int(x) for x in m.groups())
        orders = {True: [(b, a)], False: [(a, b)], None: [(b, a), (a, b)]}[day_first]
        dates = {date(year, month, day) for month, day in orders if 1 <= month <= 12 and _valid(year, month, day)}
        if len(dates) == 1:
            found.append((m.start(), dates.pop()))
    for pattern, parts in _DATE_PATTERNS:
        for m in pattern.finditer(t):
            year, month, day = (int(x) for x in parts(m))
            if not month:
                continue
            try:
                found.append((m.start(), date(year, month, day)))
            except ValueError:
                continue
    return min(found)[1] if found else None


# ---------------------------------------------------------------- numbers as written

_WRITTEN_NUMBER = re.compile(_NOT_IN_NUMBER_BEFORE + _NUMBER + _NOT_IN_NUMBER_AFTER)


def numbers_written(text: str) -> list[str]:
    """Every number in the text as written (ASCII digits, thousands commas removed): "٤٥٫٢٧٪" gives ["45.27"].
    The verifier uses it to know the precision a claim states (45 against 45.27). When the text writes numbers in
    digits, only those are returned; numbers in words are returned only from a text that has no digits."""
    digits = _ARABIC_COMMA_IN_NUMBER.sub(",", normalize_arabic(text).translate(_ARABIC_SEPARATORS))
    written = [m.group().replace(",", "") for m in _WRITTEN_NUMBER.finditer(digits)]
    if written:
        return written            # numbers in digits state their precision; words are read only when there are none
    return [m.group().replace(",", "") for m in _WRITTEN_NUMBER.finditer(_prepare(text))]
