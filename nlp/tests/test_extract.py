"""Extraction: sentences, project, value parsing, and the regex-v1 rules. Sentences are invented for these tests."""
import json

import pytest

from nlp.extract import common as C
from nlp.extract import regex_v1
from nlp.schema import check_claim


def test_sentences_keep_quoted_names_and_numbers_whole():
    text = ("تقرير حالة المشروع: Test Project (P000001)\nتاريخ التقرير: 1 يناير 2030\n\n"
            "بلغ الصرف 12.5 مليون دولار. حالة الإجراء «Hire staff. Then train them.»: مكتمل.\n\nهل تم ذلك؟")
    assert C.sentences(text) == ["بلغ الصرف 12.5 مليون دولار.", "حالة الإجراء «Hire staff. Then train them.»: مكتمل.",
                                 "هل تم ذلك؟"]
    for s in C.sentences(text):
        assert s in text


def test_project_only_when_the_text_names_exactly_one():
    assert C.project_of("مشروع (P000001) و P000001") == "P000001"
    assert C.project_of("P000001 و P000002") is None
    assert C.project_of("لا يوجد رقم") is None
    assert C.project_of("XP0000012") is None


@pytest.mark.parametrize("words, expected", [
    ("مرضٍ إلى حد ما", "Moderately Satisfactory"),
    ("غير مرضٍ إلى حد ما", "Moderately Unsatisfactory"),
    ("غيرُ مرضٍ", "Unsatisfactory"),
    ("مرضٍ جدًا", "Highly Satisfactory"),
    ("مرضٍ", "Satisfactory"),
    ("Moderately Satisfactory", "Moderately Satisfactory"),
    ("ممتاز", None),
])
def test_ratings_to_record_form(words, expected):
    assert C.parse_value("rating", words, words) == expected


@pytest.mark.parametrize("words, expected", [
    ("تم إنجازه", "Completed"), ("قيد التنفيذ", "In Progress"), ("لم يبدأ العمل عليها", "Not started"),
    ("متأخر", "Delayed"), ("لم يحن موعده بعد", "Not Yet Due"), ("تم إلغاؤه", "Dropped"), ("غامض", None),
])
def test_statuses_to_record_form(words, expected):
    assert C.parse_value("action_status", words, words) == expected


def test_numbers_and_dates():
    assert C.parse_value("disbursed", "٣٣٫٢ مليون دولار", "x") == 33.2
    assert C.parse_value("pct", "٧١٪", "x") == 71.0
    assert C.parse_value("indicator", "71%", "x") == 71.0
    assert C.parse_value("indicator", "١٢٣٤.", "x") == 1234.0
    assert C.parse_value("closing", "05/06/2031", "ينتهي في 05/06/2031.") == "2031-06-05"   # Arabic text: day first
    assert C.parse_value("closing", "05/06/2031", "closes on 05/06/2031.") is None           # order unknown
    assert C.parse_value("action_owner", "  Ministry  of Water ", "x") == "Ministry of Water"
    assert C.parse_value("none", "anything", "x") is None


@pytest.mark.parametrize("sentence, claim_type, value", [
    ("بلغت المبالغ المصروفة 12.5 مليون دولار.", "disbursed", 12.5),
    ("وصلت نسبة الصرف إلى 61 في المائة.", "pct", 61.0),
    ("يُغلق المشروع في 15 مارس 2031.", "closing", "2031-03-15"),
    ("كان تاريخ الإغلاق الأصلي 15/03/2031.", "closing_original", "2031-03-15"),
    ("جاء تقييم التقدم في التنفيذ مرضٍ إلى حد ما.", "rating", "Moderately Satisfactory"),
    ("حالة الإجراء «Raise inspections by 20% in 2031»: متأخر.", "action_status", "Delayed"),
    ("الجهة المسؤولة عن الإجراء «Publish 4 reports» هي Ministry of Water.", "action_owner", "Ministry of Water"),
    ("بلغت القيمة الحالية لمؤشر «Schools built in 2030» 17.", "indicator", 17.0),
    ("موعد انتهاء مهمة «تدريب الفرق» هو 15/03/2031.", "task_finish", "2031-03-15"),
    ("مهمة «تدريب الفرق» قيد التنفيذ.", "task_status", "In Progress"),
    ("عقد الفريق ثلاثة اجتماعات.", "none", None),
])
def test_regex_rules(sentence, claim_type, value):
    [claim] = regex_v1.extract(f"تقرير (P000001)\n\n{sentence}")
    assert check_claim(claim) == {"claim": sentence, "project": "P000001", "type": claim_type, "value": value, "date": None}


# ---------------------------------------------------------------- llm-v1, with a fake model

from nlp.extract import llm_v1  # noqa: E402
from nlp.llm import client as LLM  # noqa: E402


def test_examples_are_never_the_report_or_its_project():
    for project, text, _ in llm_v1.examples():
        for shot_project, shot_text, _ in llm_v1.pick_examples(text, 3):
            assert shot_text != text and shot_project != project
    assert len(llm_v1.pick_examples("new report (P000001)", 2)) == 2


def test_the_model_points_and_our_code_reads_the_value(monkeypatch):
    text = "تقرير (P000001)\n\nبلغت نسبة الصرف ٦١٪ من التمويل. عقد الفريق ورشة عمل. صُرف 3.80 مليون دولار."
    answer = {"claims": [
        {"sentence": "بلغت نسبة الصرف ٦١٪ من التمويل.", "type": "pct", "value_text": "٦١٪"},
        {"sentence": "عقد الفريق ورشة عمل.", "type": "none", "value_text": None},
        {"sentence": "صُرف 3.80 مليون دولار.", "type": "disbursed", "value_text": "3.80"},       # no currency in value_text
        {"sentence": "جملة غير موجودة.", "type": "none", "value_text": None},                 # not in the text
        {"sentence": "بلغت نسبة الصرف ٦١٪ من التمويل.", "type": "pct", "value_text": "70%"},  # repeated
    ]}
    backend = LLM.FakeBackend(lambda request: json.dumps(answer, ensure_ascii=False))
    monkeypatch.setattr(llm_v1, "get_client", lambda: LLM.CachedClient(backend, LLM.CACHE_DIR / "_test_unused"))
    monkeypatch.setattr(LLM.CachedClient, "complete", lambda self, request: self.backend.complete(request))
    claims = llm_v1.extract(text)
    assert [check_claim(c) for c in claims] == [
        {"claim": "بلغت نسبة الصرف ٦١٪ من التمويل.", "project": "P000001", "type": "pct", "value": 61.0, "date": None},
        {"claim": "عقد الفريق ورشة عمل.", "project": "P000001", "type": "none", "value": None, "date": None},
        {"claim": "صُرف 3.80 مليون دولار.", "project": "P000001", "type": "disbursed", "value": 3.8, "date": None}]
    [request] = backend.requests
    assert request.json_schema == llm_v1.OUTPUT_SCHEMA and "Report to process" in request.user


def test_an_answer_that_is_not_json_gives_no_claims(monkeypatch):
    backend = LLM.FakeBackend(lambda request: LLM.LLMResponse(text="", stop_reason="refusal"))
    monkeypatch.setattr(llm_v1, "get_client", lambda: LLM.CachedClient(backend, LLM.CACHE_DIR / "_test_unused"))
    monkeypatch.setattr(LLM.CachedClient, "complete", lambda self, request: self.backend.complete(request))
    assert llm_v1.extract("تقرير (P000001)\n\nجملة.") == []


def test_without_value_words_a_quoted_name_gives_no_value():
    sentence = "بلغت القيمة الحالية لمؤشر «Schools built by 2030» حتى الآن."
    assert C.parse_value("indicator", None, sentence) is None
    assert C.parse_value("task_finish", None, "مهمة «إنجاز 15 مارس 2031» جارية.") is None
    assert C.parse_value("indicator", None, "بلغت القيمة الحالية لمؤشر «Schools built by 2030» 17.") == 17.0


def test_examples_never_show_a_dev_only_wording():
    import yaml as _yaml
    templates = _yaml.safe_load((llm_v1.DEV_DIR / "templates.yaml").read_text(encoding="utf-8"))["templates"]
    dev_only = {w["id"] for wordings in templates.values() for w in wordings if w.get("dev_only")}
    hidden = [r["claim_text_ar"] for r in llm_v1.read_csv(llm_v1.DEV_DIR / "dev_claims.csv") if r["template_id"] in dev_only]
    assert hidden
    for _, text, answer in llm_v1.examples():
        for sentence in hidden:
            assert sentence not in text and sentence not in answer
        for claim in json.loads(answer)["claims"]:
            assert claim["sentence"] in text


# ---------------------------------------------------------------- step 4b round 1: counts and the risk scale

@pytest.mark.parametrize("words, value", [
    ("٤٠ ألف أسرة", 40_000.0), ("٢٫٥ مليون مستفيد", 2_500_000.0), ("٧ مليارات لتر", 7_000_000_000.0),
    ("ستة آلاف طالب", 6_000.0), ("ثلاثة ملايين شجرة", 3_000_000.0), ("أربعة مليارات", 4_000_000_000.0),
    ("8 thousand households", 8_000.0), ("1.5 million people", 1_500_000.0), ("٩٠٠ كيلومتر", 900.0),
])
def test_an_indicator_count_with_a_scale_word_is_the_full_number(words, value):
    assert C.parse_value("indicator", words, words) == value


def test_amounts_stay_in_millions():
    assert C.parse_value("disbursed", "٤٠ مليون دولار", "x") == 40.0
    assert C.parse_value("disbursed", "ثلاثة ملايين دولار", "x") == 3.0


@pytest.mark.parametrize("sentence, expected", [
    ("قدّر فريق المتابعة أن مستوى الخطر منخفض.", "Low"),
    ("تبقى درجة الخطورة متدنية.", "Low"),
    ("يرى التقرير أن مخاطر التمويل متوسطة.", "Moderate"),
    ("قُدّر الخطر الإجمالي بأنه معتدل.", "Moderate"),
    ("يُعدّ خطر التأخير كبيرًا.", "Substantial"),
    ("يبقى تقييم المخاطر جوهريًا.", "Substantial"),
    ("مستوى المخاطر لهذا العام مرتفع.", "High"),
    ("خطر التنفيذ عالٍ.", "High"),
    ("Overall risk is rated Substantial.", "Substantial"),
])
def test_a_risk_rating_in_both_genders_gets_its_record_value(sentence, expected):
    assert C.parse_value("rating", None, sentence) == expected


def test_risk_words_are_read_only_when_the_sentence_speaks_of_risk():
    assert C.parse_value("rating", None, "تحسّن تقييم التنفيذ بشكل كبير.") is None
    assert C.parse_value("rating", None, "تقييم التنفيذ مرضٍ رغم ضغط كبير.") == "Satisfactory"


def test_the_satisfaction_scale_wins_over_the_risk_scale():
    assert C.parse_value("rating", None, "التنفيذ مرضٍ رغم المخاطر الكبيرة.") == "Satisfactory"
    assert C.parse_value("rating", None, "التقدم مرضٍ بدرجة متوسطة مع وجود مخاطر.") == "Moderately Satisfactory"


def test_the_verb_forms_of_delayed():
    assert C.parse_value("task_status", "تأخّر", "تأخّر تسليم المعدات.") == "Delayed"
    assert C.parse_value("action_status", "تأخرت", "تأخرت اللجنة في إصدار القرار.") == "Delayed"


# ---------------------------------------------------------------- part 1b: status wordings from general usage
# Invented sentences, one per form; each form is in both genders and, where Arabic has one, active and passive.

@pytest.mark.parametrize("sentence, expected", [
    ("العمل متواصل على تجهيز المختبر.", "In Progress"), ("الأعمال متواصلة في الموقع.", "In Progress"),
    ("التدريب مستمر حتى الآن.", "In Progress"), ("المراجعة مستمرة.", "In Progress"),
    ("ما زال التوريد جاريًا.", "In Progress"), ("لا تزال المراجعة جارية.", "In Progress"),
    ("التصميم جارٍ تنفيذه.", "In Progress"), ("الخطة جارٍ تنفيذها.", "In Progress"),
    ("يتواصل العمل على الدليل.", "In Progress"), ("تستمر أعمال الحفر.", "In Progress"),
    ("استُكمل إعداد الدليل.", "Completed"), ("استكملت الوحدة الدراسة.", "Completed"),
    ("أُنجز التقييم.", "Completed"), ("أنجزت اللجنة التقرير.", "Completed"),
    ("تم إنجاز المسح الميداني.", "Completed"), ("تم استكمال التوريد.", "Completed"), ("تم تنفيذها بالكامل.", "Completed"),
    ("تم الانتهاء من التركيب.", "Completed"), ("انتهى العمل على النظام.", "Completed"), ("انتهت أعمال الصيانة.", "Completed"),
    ("فرغ الفريق من المراجعة.", "Completed"), ("فرغت الوزارة من الإجراءات.", "Completed"),
    ("لم يُشرع في التنفيذ.", "Not started"), ("لم تشرع الوحدة في الحملة.", "Not started"),
    ("لم ينطلق البرنامج.", "Not started"), ("لم تنطلق الحملة.", "Not started"),
    ("لم يباشر المقاول الأعمال.", "Not started"), ("لم تباشر الشركة العمل.", "Not started"),
    ("أُلغي العقد.", "Dropped"), ("أُلغيت الدورة.", "Dropped"), ("أُسقط البند من الخطة.", "Dropped"),
    ("أُسقطت المرحلة الثانية.", "Dropped"), ("تم إسقاطه من الخطة.", "Dropped"),
    ("المشروع الفرعي متعثر.", "Delayed"), ("الأعمال متعثرة.", "Delayed"), ("تعثّرت أعمال البناء.", "Delayed"),
])
def test_status_wordings_from_general_usage(sentence, expected):
    assert C.parse_value("task_status", None, sentence) == expected
    assert C.parse_value("action_status", None, sentence) == expected


@pytest.mark.parametrize("sentence", ["لم يتم إنجاز المسح.", "يتم تنفيذ الخطة على مراحل."])
def test_a_negated_or_present_tense_tam_is_no_completed(sentence):
    assert C.parse_value("task_status", None, sentence) != "Completed"
