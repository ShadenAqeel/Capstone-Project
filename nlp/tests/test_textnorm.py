"""textnorm: the normalizer, and the parsers for amounts, percentages and dates (Arabic and English).

Arabic cases are ported from the archived PF-A tests (amounts now read in millions). English cases are
the forms named in SPEC step 0 and the forms counted in reports.csv key_issues, with values invented for
these tests (17.35, 61.25, 2031-03-15 appear in no row of reports.csv or facts.csv). Never put a value
of a held-out project here: the SPEC's own examples come from one.
"""
import re
from datetime import date

import pytest

from nlp import textnorm as T


def test_normalizer_never_changes_digits():
    text = "المبلغ ١٧٫٣٥ مليون بتاريخ ٢٨/٠٢/٢٠٢٧ و 1.1 مليون و ۴۵٪"
    assert re.findall(r"\d", T.normalize_arabic(text)) == re.findall(r"\d", text.translate(T.ARABIC_INDIC))


def test_offsets_map_back_to_the_original():
    text = "  تمّ   اعتمادُ\nالنسخة ٣  "
    norm, back = T.normalize_with_offsets(text)
    assert norm == T.normalize_arabic(text)
    assert len(back) == len(norm)
    start = norm.index("النسخه")
    assert text[back[start]:].startswith("النسخة")


@pytest.mark.parametrize("text, expected", [
    # English, as written in World Bank reports
    ("disbursed US$ 17.35 million to date", 17.35),
    ("disbursed US$17.35 million", 17.35),
    ("USD 12.3 million has been disbursed", 12.3),
    ("a $50 million loan", 50.0),
    ("a total of US$1.2 billion", 1200.0),
    ("US$ 500,000 was disbursed", 0.5),
    ("US$ 1,250.5 million", 1250.5),
    ("US$17.35m disbursed", 17.35),
    ("EUR 3.2 million", 3.2),
    ("12.3 million US dollars", 12.3),
    ("nothing has been disbursed", 0.0),
    ("no disbursement has been made", 0.0),
    ("2 million beneficiaries and US$ 30 million disbursed", 30.0),   # a count is no amount
    ("December 2024 USD 30 million was disbursed", 30.0),             # the code belongs to the next number
    # Arabic
    ("بلغ المبلغ المصروف 17.35 مليون دولار", 17.35),
    ("صُرف ١٧٫٣٥ مليون دولار أمريكي", 17.35),
    ("صرف 1.2 مليار دولار", 1200.0),
    ("بلغ الإنفاق 950 ألف دولار", 0.95),
    ("الإنفاق ٢٬٥٠٠٬٠٠٠ دينار", 2.5),              # Arabic thousands mark
    ("الإنفاق 760،000 ريال", 0.76),                # Arabic comma as thousands separator
    ("لا يوجد إنفاق على المشروع حتى الآن", 0.0),
    ("لم يتم أي صرف حتى الآن", 0.0),
    # not amounts
    ("closing date 15-Mar-2031", None),
    ("disbursement reached 61 percent", None),
    ("rated Moderately Satisfactory in 2024", None),
    ("5 more schools", None),
    ("reaching 2 million beneficiaries", None),
    ("2 مليون نسمة", None),
    ("no disbursement delays were reported", None),
    ("no disbursement since the last mission", None),
    ("لم يتم صرف كامل المبلغ", None),            # not fully disbursed: no zero stated
    ("أولا صرف المبلغ", None),
    ("مثلا إنفاق المبلغ", None),
    ("Ahmad 5 schools", None),                     # a currency code only as a word of its own
    ("ضمن حدود الميزانية", None),
    ("الإنفاق 1،5 مليون ريال", None),              # comma as decimal mark: ambiguous, never read
    ("انتهى العمل في 30/11/2026", None),
])
def test_amounts_in_millions(text, expected):
    assert T.parse_amount(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("61 percent of the loan", 61.0),
    ("61.25 percent disbursed", 61.25),
    ("about 61 per cent", 61.0),
    ("61% disbursed", 61.0),
    ("61 % disbursed", 61.0),
    ("نسبة الصرف ٦١٪", 61.0),
    ("نسبة الصرف ٦١٫٢٥٪", 61.25),
    ("بنسبة %61 من القرض", 61.0),
    ("61 في المائة", 61.0),
    ("61 في المئة", 61.0),
    ("61 بالمائة", 61.0),
    ("US$ 17.35 million", None),
    ("a total of 61 schools", None),
    ("closing on 15/03/2031", None),
])
def test_percentages(text, expected):
    assert T.parse_percent(text) == expected


@pytest.mark.parametrize("text, expected", [
    # English
    ("closing date 15-Mar-2031", date(2031, 3, 15)),
    ("closing date 15-MAR-2031", date(2031, 3, 15)),
    ("extended to 15 March 2031", date(2031, 3, 15)),
    ("extended to March 15, 2031", date(2031, 3, 15)),
    ("extended to Mar. 15, 2031", date(2031, 3, 15)),
    ("by December 31st, 2027", date(2027, 12, 31)),
    ("on 1st Sept 2026", date(2026, 9, 1)),
    ("approved on 2024-03-15", date(2024, 3, 15)),
    ("closing in March 2031", None),           # a month alone is not a date
    ("31-Feb-2031", None),                        # not a calendar date
    ("may 2031 bring", None),
    # Arabic, day first
    ("ينتهي المشروع في ٢٨/٠٢/٢٠٢٧", date(2027, 2, 28)),
    ("الموعد المعتمد هو 31 ديسمبر 2026", date(2026, 12, 31)),
    ("تاريخ الإغلاق 15 اذار 2031", date(2031, 3, 15)),
    ("تاريخ الإغلاق 15 مارس 2031", date(2031, 3, 15)),
    ("في نهاية مارس 2031", None),
    ("03/15/2031", date(2031, 3, 15)),           # only one order gives a calendar date
    ("05/06/2031", None),                         # both orders do: never guessed
    # the first date in the text
    ("moved from 31 December 2026 to 15-Mar-2031", date(2026, 12, 31)),
])
def test_dates(text, expected):
    assert T.parse_date(text) == expected


def test_long_arabic_dates_are_read_back():
    for month in range(1, 13):
        day = date(2030, month, 9)
        assert T.parse_date(T.format_date_long(day)) == day


def test_numeric_dates_follow_the_order_the_caller_knows():
    assert T.parse_date("05/06/2031", day_first=True) == date(2031, 6, 5)
    assert T.parse_date("05/06/2031", day_first=False) == date(2031, 5, 6)
    assert T.parse_date("15/03/2031", day_first=False) is None
