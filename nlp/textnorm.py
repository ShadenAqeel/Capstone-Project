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


def _prepare(text: str) -> str:
    return _ARABIC_COMMA_IN_NUMBER.sub(",", normalize_arabic(text).translate(_ARABIC_SEPARATORS))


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
_SCALES = {"million": 1.0, "mn": 1.0, "m": 1.0, "مليون": 1.0,
           "billion": 1000.0, "bn": 1000.0, "مليار": 1000.0,
           "thousand": 0.001, "الف": 0.001}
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
}
_EN_MONTHS = {name: number for number, names in enumerate((
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
    ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sept", "sep"),
    ("october", "oct"), ("november", "nov"), ("december", "dec")), start=1) for name in names}


def _alternation(names) -> str:
    return "|".join(sorted(map(re.escape, names), key=len, reverse=True))


_AR_MONTH = _alternation(_AR_MONTHS)
_EN_MONTH = rf"(?:{_alternation(_EN_MONTHS)})\b\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_DATE_PATTERNS = (
    (re.compile(r"(?<![\d\-/])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)"), lambda m: (m[1], m[2], m[3])),
    (re.compile(r"(?<!\d)(\d{1,2})\s+(" + _AR_MONTH + r")\s+(\d{4})(?!\d)"),
     lambda m: (m[3], _AR_MONTHS[m[2]], m[1])),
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
    t = normalize_arabic(text)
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
            try:
                found.append((m.start(), date(year, month, day)))
            except ValueError:
                continue
    return min(found)[1] if found else None


# ---------------------------------------------------------------- numbers as written

_WRITTEN_NUMBER = re.compile(_NOT_IN_NUMBER_BEFORE + _NUMBER + _NOT_IN_NUMBER_AFTER)


def numbers_written(text: str) -> list[str]:
    """Every number in the text as written (ASCII digits, thousands commas removed): "٤٥٫٢٧٪" gives ["45.27"].
    The verifier uses it to know the precision a claim states (45 against 45.27)."""
    return [m.group().replace(",", "") for m in _WRITTEN_NUMBER.finditer(_prepare(text))]
