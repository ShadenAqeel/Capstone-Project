"""Numbers in words, day ordinals and the three month-name conventions. Every example is written from Arabic
grammar for these tests (invented values), not taken from a development or test report."""
from datetime import date

import pytest

from nlp.textnorm import (
    counts_written,
    numbers_written,
    parse_amount,
    parse_count,
    parse_date,
    parse_percent,
    with_number_words,
)


def number(text: str) -> float | None:
    found = numbers_written(text)
    return float(found[0]) if len(found) == 1 else None


# ---------------------------------------------------------------- cardinals

@pytest.mark.parametrize("words, value", [
    ("صفر", 0), ("واحد", 1), ("واحدة", 1), ("اثنان", 2), ("اثنتين", 2), ("ثلاث", 3), ("ثمانية", 8), ("ثماني", 8),
    ("عشرة", 10), ("أحد عشر", 11), ("إحدى عشرة", 11), ("اثنا عشر", 12), ("اثنتي عشرة", 12),
    ("ثلاثة عشر", 13), ("تسع عشرة", 19),
    ("عشرون", 20), ("ثلاثين", 30), ("سبعة وأربعون", 47), ("واحد وتسعين", 91), ("ست وستين", 66),
])
def test_units_teens_and_tens_in_both_genders_and_cases(words, value):
    assert number(words) == value


@pytest.mark.parametrize("words, value", [
    ("مائة", 100), ("مئة", 100), ("مئتان", 200), ("مائتين", 200), ("ثلاثمائة", 300), ("ثلاث مئة", 300),
    ("تسعمئة وتسعة", 909), ("مئتان وخمسة", 205), ("ثلاث مائة وخمسون", 350),
    ("ألف", 1000), ("ألفان", 2000), ("ألفين", 2000), ("ثلاثة آلاف", 3000), ("عشرون ألفاً", 20000), ("خمسة عشر مليوناً", 15_000_000),
    ("مئة ألف", 100000), ("ثلاثة آلاف وستمائة واثنا عشر", 3612),
    ("مليون", 1_000_000), ("مليونان", 2_000_000), ("أربعة ملايين", 4_000_000),
    ("مليون ومئتا ألف", 1_200_000), ("ستة ملايين وأربعمائة ألف وثلاثون", 6_400_030),
])
def test_hundreds_thousands_and_millions(words, value):
    assert number(words) == value


@pytest.mark.parametrize("words, written", [
    ("خمسة فاصلة سبعة", "5.7"), ("اثنا عشر فاصلة صفر ثلاثة", "12.03"), ("ثلاثون فاصلة خمسة وعشرون", "30.25"),
    ("صفر فاصلة صفر صفر ثمانية", "0.008"),
])
def test_decimals_after_faasila_keep_their_digits(words, written):
    assert numbers_written(words) == [written]


@pytest.mark.parametrize("text, value", [
    ("بلغت النسبة ستة وثلاثين بالمئة", 36.0), ("تسعة عشر في المائة", 19.0), ("سبعة عشر فاصلة خمسة في المئة", 17.5),
    ("بلغت النسبة أربعين بالمائة.", 40.0),
])
def test_percentages_in_words(text, value):
    assert parse_percent(text) == value


@pytest.mark.parametrize("text, value", [
    ("ثلاثة ملايين وخمسمائة ألف دولار", 3.5), ("سبعة فاصلة اثنان مليون دولار", 7.2),
    ("خمسة عشر مليون يورو", 15.0), ("مليونان من الدولارات", None), ("مليون دولار", 1.0), ("٤٫٧ مليون دولار", 4.7),
])
def test_amounts_in_words_are_read_in_millions(text, value):
    assert parse_amount(text) == value


@pytest.mark.parametrize("text", ["أحد المؤشرات الرئيسية", "في الربع الثاني", "الأول من نوعه", "آلاف المستفيدين",
                                  "ملايين الدولارات", "مليونا", "ألفاً"])
def test_words_that_are_not_a_stated_number_stay_words(text):
    assert numbers_written(text) == []


def test_a_scale_word_after_digits_stays_a_scale():
    assert with_number_words("2.3 مليون دولار") == "2.3 مليون دولار"


# ---------------------------------------------------------------- dates

@pytest.mark.parametrize("text, day", [
    ("الأول من نيسان 2032", 1), ("الأولى من نيسان 2032", 1), ("أول نيسان 2032", 1),
    ("الثاني من نيسان 2032", 2), ("الثالثة من نيسان 2032", 3), ("العاشر من نيسان 2032", 10),
    ("الحادي عشر من نيسان 2032", 11), ("الحادية عشرة من نيسان 2032", 11), ("الثاني عشر من نيسان 2032", 12),
    ("الخامس عشر من نيسان 2032", 15), ("التاسعة عشرة من نيسان 2032", 19), ("العشرين من نيسان 2032", 20),
    ("الحادي والعشرين من نيسان 2032", 21), ("الثانية والعشرون من نيسان 2032", 22),
    ("السابع والعشرين من نيسان 2032", 27), ("الثلاثين من نيسان 2032", 30), ("ثاني عشر نيسان 2032", 12),
])
def test_day_ordinals_in_both_genders_with_and_without_the_article(text, day):
    assert parse_date(text) == date(2032, 4, day)


def test_the_thirty_first():
    assert parse_date("الحادي والثلاثين من آب 2033") == date(2033, 8, 31)
    assert parse_date("الحادي والثلاثون من نيسان 2033") is None           # April has 30 days


@pytest.mark.parametrize("name, month", [
    ("يناير", 1), ("فبراير", 2), ("مارس", 3), ("أبريل", 4), ("مايو", 5), ("يونيو", 6), ("يوليو", 7),
    ("أغسطس", 8), ("سبتمبر", 9), ("أكتوبر", 10), ("نوفمبر", 11), ("ديسمبر", 12),
    ("كانون الثاني", 1), ("شباط", 2), ("آذار", 3), ("نيسان", 4), ("أيار", 5), ("حزيران", 6), ("تموز", 7),
    ("آب", 8), ("أيلول", 9), ("تشرين الأول", 10), ("تشرين الثاني", 11), ("كانون الأول", 12),
    ("ماي", 5), ("يوليوز", 7), ("غشت", 8), ("شتنبر", 9), ("نونبر", 11), ("دجنبر", 12),
])
def test_three_month_name_conventions(name, month):
    assert parse_date(f"4 {name} 2029") == date(2029, month, 4)
    assert parse_date(f"الرابع من {name} 2029") == date(2029, month, 4)


@pytest.mark.parametrize("text, expected", [
    ("العاشر من آذار/مارس 2031", date(2031, 3, 10)), ("10 شباط / فبراير 2031", date(2031, 2, 10)),
    ("السابع عشر من كانون الثاني (يناير) 2030", date(2030, 1, 17)), ("8 آذار/أبريل 2031", None),
])
def test_double_month_forms_must_agree(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("الثانية والعشرين من شهر ماي سنة ألفين وثلاثين", date(2030, 5, 22)),
    ("4 من شهر غشت عام 2029", date(2029, 8, 4)),
    ("يوم 9 من شهر شتنبر لعام ألفين وستة وعشرين", date(2026, 9, 9)),
    ("السادس من حزيران عام ألف وتسعمائة وتسعة وتسعين", date(1999, 6, 6)),
    ("عشرين يوليوز 2027", date(2027, 7, 20)),
])
def test_years_in_words_and_connecting_words(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize("text", ["في الربع الثاني من عام 2030", "في شهر ماي 2030", "الأول من نوعه في 2030"])
def test_no_day_is_no_date(text):
    assert parse_date(text) is None


def test_ascii_and_indic_digit_dates_are_unchanged():
    assert parse_date("15 مارس 2031") == date(2031, 3, 15)
    assert parse_date("١٥ مارس ٢٠٣١") == date(2031, 3, 15)
    assert parse_date("15/03/2031") == date(2031, 3, 15)


def test_the_second_word_of_an_ordinal_is_no_ten():
    assert numbers_written("في الأسبوع الخامس عشر من التنفيذ") == []
    assert numbers_written("للمرة الحادية عشرة") == []


def test_digits_win_over_words_in_the_same_text():
    assert numbers_written("نفذ إجراء واحد على الأقل وبلغ العدد 2310") == ["2310"]
    assert numbers_written("ستة وسبعون بالمئة أي 76.0 في المئة") == ["76.0"]


# ---------------------------------------------------------------- step 4b round 1: forms the pairs build dropped

@pytest.mark.parametrize("words, value", [
    ("واحدًا وعشرين", 21), ("خمسًا وثلاثين", 35), ("ثلاثًا وأربعين", 43), ("تسعًا وتسعين", 99),
    ("ستًّا وخمسين", 56), ("ثمانيًا وستين", 68), ("عشرًا", 10), ("سبعًا", 7),
])
def test_number_words_with_tanween_or_accusative_endings(words, value):
    assert number(words) == value


def test_a_leading_unit_word_starting_with_waw_is_no_conjunction():
    assert with_number_words("واحدًا وعشرين") == "21"
    assert with_number_words("وثلاثة") == "و3"


@pytest.mark.parametrize("words, written", [
    ("ثلاثة فاصلة واحد اثنان", "3.12"), ("سبعة فاصلة أربعة ستة ثمانية", "7.468"), ("صفر فاصلة تسعة واحد", "0.91"),
    ("خمسة فاصلة صفر ثلاثة سبعة", "5.037"),
    ("خمسة فاصلة أربعة وعشرون", "5.24"),        # with و it is one number, as before
])
def test_decimals_read_digit_by_digit(words, written):
    assert numbers_written(words) == [written]


def test_billions_in_words():
    assert number("ثلاثة مليارات") == 3_000_000_000
    assert number("ملياران") == 2_000_000_000
    assert numbers_written("مليارات الدولارات") == []


@pytest.mark.parametrize("text, value", [
    ("٤٠ ألف", 40_000.0), ("3.5 مليون", 3_500_000.0), ("٧ مليارات", 7_000_000_000.0), ("عشرون ألفًا", 20_000.0),
    ("2 million", 2_000_000.0), ("٣٢٠", 320.0), ("لا رقم هنا", None),
])
def test_counts_are_full_numbers(text, value):
    assert parse_count(text) == value


# ---------------------------------------------------------------- part 1a: plural and accusative scale words

@pytest.mark.parametrize("text, value", [
    ("صُرف ٣ ملايين دولار", 3.0), ("4.5 ملايين يورو", 4.5), ("2 مليارات دولار", 2000.0),
    ("١٢ مليونًا من الدولار", None),                     # no currency word right after: no amount, as before
    ("١٢ مليونًا دولار", 12.0), ("١٥ ألفًا دولار", 0.015), ("٦ آلاف دينار", 0.006), ("14 مليارًا دولار", 14000.0),
    ("مليونا دولار", None),                              # a dual alone stays unread after no number (round 1 rule)
])
def test_amounts_with_plural_or_accusative_scale_words_after_digits(text, value):
    assert parse_amount(text) == value


@pytest.mark.parametrize("text, written", [
    ("عشرون ألفًا", [("20", 1000.0)]), ("ثلاثة ملايين", [("3", 1_000_000.0)]), ("اثنا عشر مليونًا", [("12", 1_000_000.0)]),
    ("خمسة مليارات", [("5", 1_000_000_000.0)]), ("ثلاثة آلاف وخمسمائة", []), ("مليونان", []), ("ألف", []),
    ("٧ آلاف", [("7", 1000.0)]),
])
def test_counts_in_words_keep_the_precision_of_their_scale_word(text, written):
    assert counts_written(text) == written
