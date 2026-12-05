"""textnorm: the normalizer, and the parsers for amounts, percentages and dates (Arabic and English).

Arabic cases are ported from the archived PF-A tests (amounts now read in millions). English cases are
the forms named in SPEC step 0 and the forms counted in reports.csv key_issues. The example values are
invented, not copied from any record.
"""
import re
from datetime import date

import pytest

from nlp import textnorm as T


def test_normalizer_never_changes_digits():
    text = "المبلغ ٥٦٫٥٩ مليون بتاريخ ٢٨/٠٢/٢٠٢٧ و 1.1 مليون و ۴۵٪"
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
    ("disbursed US$ 56.59 million to date", 56.59),
    ("disbursed US$56.59 million", 56.59),
    ("USD 12.3 million has been disbursed", 12.3),
    ("a $50 million loan", 50.0),
    ("a total of US$1.2 billion", 1200.0),
    ("US$ 500,000 was disbursed", 0.5),
    ("US$ 1,250.5 million", 1250.5),
    ("US$56.59m disbursed", 56.59),
    ("EUR 3.2 million", 3.2),
    ("12.3 million US dollars", 12.3),
    ("36.1 million disbursed", 36.1),             # million alone makes an amount
    ("no disbursement has been made", 0.0),
    # Arabic
    ("بلغ المبلغ المصروف 56.59 مليون دولار", 56.59),
    ("صُرف ٥٦٫٥٩ مليون دولار أمريكي", 56.59),
    ("صرف 1.2 مليار دولار", 1200.0),
    ("بلغ الإنفاق 950 ألف دولار", 0.95),
    ("الإنفاق ٢٬٥٠٠٬٠٠٠ دينار", 2.5),              # Arabic thousands mark
    ("الإنفاق 760،000 ريال", 0.76),                # Arabic comma as thousands separator
    ("لا يوجد إنفاق على المشروع حتى الآن", 0.0),
    # not amounts
    ("closing date 30-Jun-2029", None),
    ("disbursement reached 45 percent", None),
    ("rated Moderately Satisfactory in 2024", None),
    ("5 more schools", None),
    ("Ahmad 5 schools", None),                     # a currency code only as a word of its own
    ("ضمن حدود الميزانية", None),
    ("الإنفاق 1،5 مليون ريال", None),              # comma as decimal mark: ambiguous, never read
    ("انتهى العمل في 30/11/2026", None),
])
def test_amounts_in_millions(text, expected):
    assert T.parse_amount(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("45 percent of the loan", 45.0),
    ("45.27 percent disbursed", 45.27),
    ("about 45 per cent", 45.0),
    ("45% disbursed", 45.0),
    ("45 % disbursed", 45.0),
    ("نسبة الصرف ٤٥٪", 45.0),
    ("نسبة الصرف ٤٥٫٢٧٪", 45.27),
    ("بنسبة %45 من القرض", 45.0),
    ("45 في المائة", 45.0),
    ("45 في المئة", 45.0),
    ("45 بالمائة", 45.0),
    ("US$ 56.59 million", None),
    ("a total of 45 schools", None),
    ("closing on 30/06/2029", None),
])
def test_percentages(text, expected):
    assert T.parse_percent(text) == expected


@pytest.mark.parametrize("text, expected", [
    # English
    ("closing date 30-Jun-2029", date(2029, 6, 30)),
    ("closing date 30-JUN-2029", date(2029, 6, 30)),
    ("extended to 30 June 2029", date(2029, 6, 30)),
    ("extended to June 30, 2029", date(2029, 6, 30)),
    ("extended to Jun. 30, 2029", date(2029, 6, 30)),
    ("by December 31st, 2027", date(2027, 12, 31)),
    ("on 1st Sept 2026", date(2026, 9, 1)),
    ("approved on 2024-03-15", date(2024, 3, 15)),
    ("closing in December 2029", None),           # a month alone is not a date
    ("31-Feb-2029", None),                        # not a calendar date
    ("may 2029 bring", None),
    # Arabic, day first
    ("ينتهي المشروع في ٢٨/٠٢/٢٠٢٧", date(2027, 2, 28)),
    ("الموعد المعتمد هو 31 ديسمبر 2026", date(2026, 12, 31)),
    ("تاريخ الإغلاق 30 حزيران 2029", date(2029, 6, 30)),
    ("تاريخ الإغلاق 30 يونيو 2029", date(2029, 6, 30)),
    ("في نهاية مارس 2029", None),
    ("06/30/2029", None),                         # month first: never guessed
    # the first date in the text
    ("moved from 31 December 2026 to 30-Jun-2029", date(2026, 12, 31)),
])
def test_dates(text, expected):
    assert T.parse_date(text) == expected


def test_long_arabic_dates_are_read_back():
    for month in range(1, 13):
        day = date(2030, month, 9)
        assert T.parse_date(T.format_date_long(day)) == day
