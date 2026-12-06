"""rules-tfidf: evidence lookup, the comparison rules, and missing evidence. Small invented tables, passed as a parameter."""
import pytest

from nlp.schema import check_verdict
from nlp.verify.rules import Tables, verify

REPORTS = [
    {"doc_id": "D1", "project_id": "P000001", "report_date": "2030-01-10", "seq_no": "1", "disbursed_m": "10.00",
     "pct_disbursed": "20.00", "rev_closing": "2031-06-30", "orig_closing": "2031-06-30", "pdo_curr": "Satisfactory",
     "ip_curr": "Satisfactory", "risk_curr": "Moderate"},
    {"doc_id": "D2", "project_id": "P000001", "report_date": "2030-07-10", "seq_no": "2", "disbursed_m": "17.35",
     "pct_disbursed": "61.27", "rev_closing": "2032-12-31", "orig_closing": "2031-06-30",
     "pdo_curr": "Moderately Satisfactory", "ip_curr": "Moderately Unsatisfactory", "risk_curr": "Substantial"},
    {"doc_id": "D3", "project_id": "P000002", "report_date": "2030-07-10", "seq_no": "1", "disbursed_m": "",
     "pct_disbursed": "", "rev_closing": "", "orig_closing": "", "pdo_curr": "", "ip_curr": "", "risk_curr": ""},
]
FACTS = [
    {"doc_id": "D2", "project_id": "P000001", "section": "indicator", "item": "Schools rehabilitated", "field": "current", "value": "12.00"},
    {"doc_id": "D2", "project_id": "P000001", "section": "indicator", "item": "Schools rehabilitated", "field": "target", "value": "40.00"},
    {"doc_id": "D2", "project_id": "P000001", "section": "indicator", "item": "Teachers trained in new curriculum", "field": "current", "value": "1,250.00"},
    {"doc_id": "D2", "project_id": "P000001", "section": "action_plan", "item": "Publish procurement plans online", "field": "status", "value": "In Progress"},
    {"doc_id": "D2", "project_id": "P000001", "section": "action_plan", "item": "Publish procurement plans online", "field": "responsibility", "value": "Ministry of Finance"},
    {"doc_id": "D2", "project_id": "P000001", "section": "action_plan", "item": "Hire environmental specialist", "field": "status", "value": "Completed"},
    {"doc_id": "D1", "project_id": "P000001", "section": "indicator", "item": "Old indicator", "field": "current", "value": "5.00"},
]
TASKS = {"portfolio.csv": [
    {"project_id": "P000001", "task_id": "T1", "task_name": "Prepare bidding documents", "task_name_ar": "إعداد وثائق المناقصة",
     "planned_finish": "2030-09-15", "status": "Completed"},
    {"project_id": "P000001", "task_id": "T2", "task_name": "Train implementing staff", "task_name_ar": "تدريب الكوادر المنفذة",
     "planned_finish": "2031-02-01", "status": "Not started"},
]}
TABLES = Tables.from_rows(REPORTS, FACTS, TASKS)


def check(sentence, claim_type, value, project="P000001"):
    claim = {"claim": sentence, "project": project, "type": claim_type, "value": value, "date": None}
    return check_verdict(verify(claim, TABLES))


@pytest.mark.parametrize("sentence, value, label", [
    ("بلغت نسبة الصرف 61% من التمويل.", 61.0, "consistent"),          # 61 against 61.27: rounded as written
    ("بلغت نسبة الصرف 61.27% من التمويل.", 61.27, "consistent"),
    ("بلغت نسبة الصرف 61.3% من التمويل.", 61.3, "consistent"),
    ("بلغت نسبة الصرف ٦١٫٢٧٪ من التمويل.", 61.27, "consistent"),
    ("بلغت نسبة الصرف 62% من التمويل.", 62.0, "contradicting"),
    ("بلغت نسبة الصرف 61.2% من التمويل.", 61.2, "contradicting"),
])
def test_numbers_are_compared_at_the_precision_written(sentence, value, label):
    assert check(sentence, "pct", value)["label"] == label


def test_amounts_use_the_latest_report():
    v = check("بلغ الصرف 17.35 مليون دولار.", "disbursed", 17.35)
    assert v["label"] == "consistent"
    assert v["evidence"] == {"file": "reports.csv", "ref": "D2:disbursed_m", "value": "17.35"}
    assert check("بلغ الصرف 10 مليون دولار.", "disbursed", 10.0)["label"] == "contradicting"   # an older report's value


def test_dates_must_be_equal_and_an_outdated_closing_date_is_named():
    assert check("يغلق المشروع في 31/12/2032.", "closing", "2032-12-31")["label"] == "consistent"
    outdated = check("يغلق المشروع في 30/06/2031.", "closing", "2031-06-30")
    assert outdated["label"] == "contradicting" and "extended" in outdated["reason"]
    assert check("الإغلاق الأصلي 30/06/2031.", "closing_original", "2031-06-30")["label"] == "consistent"
    assert check("الإغلاق الأصلي 01/07/2031.", "closing_original", "2031-07-01")["label"] == "contradicting"


def test_ratings_pick_their_kind_and_map_arabic_wording():
    pdo = check("تقييم التقدم نحو تحقيق الهدف الإنمائي مرضٍ إلى حد ما.", "rating", "Moderately Satisfactory")
    assert pdo["label"] == "consistent" and pdo["evidence"]["ref"] == "D2:pdo_curr"
    ip = check("تقييم التقدم في التنفيذ مرضٍ إلى حد ما.", "rating", "Moderately Satisfactory")
    assert ip["label"] == "contradicting" and ip["evidence"]["ref"] == "D2:ip_curr"
    assert check("تقييم التقدم في التنفيذ غير مرضٍ إلى حد ما.", "rating", "غير مرضٍ إلى حد ما")["label"] == "consistent"


@pytest.mark.parametrize("sentence", [
    "تقييم المشروع مرضٍ إلى حد ما.",                                     # no kind named
    "تقييم الهدف الإنمائي والتنفيذ مرضٍ إلى حد ما.",                      # two kinds named
])
def test_a_rating_that_does_not_say_which_gives_not_enough_evidence(sentence):
    assert check(sentence, "rating", "Moderately Satisfactory")["label"] == "not_enough_evidence"


def test_risk_rating():
    assert check("مستوى المخاطر الكلية كبير.", "rating", "Substantial")["label"] == "consistent"


def test_indicators_pick_the_row_and_the_field():
    target = check("القيمة المستهدفة لمؤشر «Schools rehabilitated» 40.", "indicator", 40.0)
    assert target["label"] == "consistent" and target["evidence"]["ref"] == "D2|indicator|Schools rehabilitated|target"
    assert check("القيمة الحالية لمؤشر «Schools rehabilitated» 40.", "indicator", 40.0)["label"] == "contradicting"
    assert check("القيمة الحالية لمؤشر «Teachers trained in new curriculum» 1250.", "indicator", 1250.0)["label"] == "consistent"


def test_an_indicator_claim_that_does_not_say_which_value_gives_not_enough_evidence():
    assert check("قيمة الأساس لمؤشر «Schools rehabilitated» 12.", "indicator", 12.0)["label"] == "not_enough_evidence"
    assert check("Schools rehabilitated: 12 achieved against a target of 40.", "indicator", 12.0)["label"] == "not_enough_evidence"


def test_actions_statuses_and_owners():
    assert check("الإجراء «Publish procurement plans online» قيد التنفيذ.", "action_status", "In Progress")["label"] == "consistent"
    assert check("الإجراء «Publish procurement plans online» مكتمل.", "action_status", "Completed")["label"] == "contradicting"
    assert check("الإجراء «Hire environmental specialist» تم إنجازه.", "action_status", "تم إنجازه")["label"] == "consistent"
    assert check("مسؤولية الإجراء «Publish procurement plans online» على Ministry of Finance.", "action_owner",
                 "Ministry of Finance")["label"] == "consistent"
    assert check("مسؤولية الإجراء «Publish procurement plans online» على PMU.", "action_owner", "PMU")["label"] == "contradicting"


def test_tasks():
    v = check("تنتهي مهمة «تدريب الكوادر المنفذة» في 01/02/2031.", "task_finish", "2031-02-01")
    assert v["label"] == "consistent" and v["evidence"] == {"file": "portfolio.csv", "ref": "T2:planned_finish", "value": "2031-02-01"}
    assert check("مهمة «إعداد وثائق المناقصة» لم تبدأ بعد.", "task_status", "Not started")["label"] == "contradicting"


@pytest.mark.parametrize("claim_type, value, project", [
    ("none", None, "P000001"),                     # type none
    ("pct", 61.0, None),                           # no project
    ("pct", None, "P000001"),                      # no readable value
    ("pct", 61.0, "P999999"),                      # no report for the project
    ("pct", 61.0, "P000002"),                      # the record holds no value
    ("task_status", "Completed", "P000002"),       # no task table for the project
    ("action_status", "Completed", "P000002"),     # no action plan rows
])
def test_missing_evidence_is_never_contradicting(claim_type, value, project):
    assert check("جملة عن المشروع.", claim_type, value, project)["label"] == "not_enough_evidence"


@pytest.mark.parametrize("sentence, claim_type, value", [
    ("الإجراء «Build a bridge» مكتمل.", "action_status", "Completed"),
    ("الإجراء «Publish annual audit reports online» مكتمل.", "action_status", "Completed"),   # shares words with a row
    ("الإجراء «Hire a procurement specialist» مكتمل.", "action_status", "Completed"),
    ("القيمة الحالية لمؤشر «Schools built» 12.", "indicator", 12.0),
    ("مهمة «إعداد التقرير السنوي» قيد التنفيذ.", "task_status", "In Progress"),
    ("الإجراء مكتمل.", "action_status", "Completed"),                                        # names no item
])
def test_an_item_not_in_the_records_gives_not_enough_evidence(sentence, claim_type, value):
    """At the default thresholds: a claim about another item is never compared with the closest row."""
    assert check(sentence, claim_type, value)["label"] == "not_enough_evidence"


def test_without_quotes_the_item_name_must_appear_whole():
    v = check("The action Hire environmental specialist is in progress.", "action_status", "In Progress")
    assert v["label"] == "contradicting" and v["evidence"]["ref"] == "D2|action_plan|Hire environmental specialist|status"


# ---------------------------------------------------------------- step 4b: a count written with a scale word

@pytest.mark.parametrize("sentence, value, record, agrees", [
    ("بلغ عدد المتدربين ١٢ ألف متدرب.", 12_000.0, "12,345.00", True),        # written to the thousand
    ("بلغ عدد المتدربين ١٢ ألف متدرب.", 12_000.0, "12,600.00", False),
    ("يستفيد ٢٫٥ مليون شخص.", 2_500_000.0, "2,512,345.00", True),            # written to the hundred thousand
    ("يستفيد ٢٫٥ مليون شخص.", 2_500_000.0, "2,580,000.00", False),
    ("بلغ العدد 12345 متدربًا.", 12_345.0, "12,345.40", True),                # digits alone: as before
])
def test_a_count_with_a_scale_word_is_compared_at_its_written_precision(sentence, value, record, agrees):
    from nlp.verify.rules import number_agrees
    assert number_agrees({"claim": sentence, "type": "indicator", "value": value}, record) is agrees


# ---------------------------------------------------------------- part 1a: plural scale words, and counts in words

@pytest.mark.parametrize("sentence, value, record, agrees", [
    ("بلغ عدد الأسر المستفيدة ٣ آلاف أسرة.", 3_000.0, "3,240.00", True),          # plural after digits: thousands
    ("بلغ عدد الأسر المستفيدة ٣ آلاف أسرة.", 3_000.0, "3,600.00", False),
    ("وصل عدد المستفيدين إلى عشرين ألفًا.", 20_000.0, "20,310.00", True),         # words ending in a scale word
    ("وصل عدد المستفيدين إلى عشرين ألفًا.", 20_000.0, "21,000.00", False),
    ("بلغ العدد ثلاثة آلاف وخمسمائة.", 3_500.0, "3,540.00", False),                # ends in hundreds: to the unit
])
def test_plural_and_word_counts_are_compared_at_their_written_precision(sentence, value, record, agrees):
    from nlp.verify.rules import number_agrees
    assert number_agrees({"claim": sentence, "type": "indicator", "value": value}, record) is agrees


def test_an_amount_with_a_plural_scale_word():
    assert check("بلغ الصرف ١٧ مليونًا دولار.", "disbursed", 17.0)["label"] == "consistent"   # 17 against 17.35
