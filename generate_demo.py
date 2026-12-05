"""
generate_demo.py - Member 1: the small GENERATED part of the data.

Run after build_data.py:  python generate_demo.py
Out:  data/demo_portfolio.csv       4 real Jordanian projects: tasks, durations, dependencies, RACI
      data/arabic_reports/r01..r10  10 short Arabic status reports with deliberate errors
      data/test_claims.csv          the 50 claims inside those reports, with labels (TEST ONLY)
      data/page_images/             32 PNG pages of real ISR PDFs (clean, blurred, rotated, low resolution)
                                    + index.csv with each page's true text and table positions (free labels)

Every claim is built from a real value in data/reports.csv or data/facts.csv, or from a task in
demo_portfolio.csv. "consistent" copies the value, "contradicting" changes it, and
"not_enough_evidence" states something that no record covers. So every label is known exactly.
"""

import json
from pathlib import Path

import pymupdf
import pandas as pd
import requests
from PIL import Image, ImageFilter

DATA = Path(__file__).parent / "data"
STATUS_DATE = pd.Timestamp("2025-03-31")  # "today" for the demo portfolio and the reports
PERIOD_AR = "الربع الأول 2025 (يناير – مارس)"

# ----------------------------------------------------------------------------
# 1. Demo portfolio: 4 real projects + invented tasks
# ----------------------------------------------------------------------------
PROJECTS = {
    "P167946": {"code": "A", "name_ar": "برنامج المرونة الزراعية وتطوير سلاسل القيمة والابتكار (ARDI)",
                "agency": "MoA"},
    "P176619": {"code": "W", "name_ar": "مشروع كفاءة قطاع المياه",
                "agency": "MWI"},
    "P180291": {"code": "G", "name_ar": "برنامج الحكومة الرقمية المتمحورة حول المواطن",
                "agency": "MODEE"},
    "P170669": {"code": "Y", "name_ar": "مشروع الشباب والتكنولوجيا والوظائف",
                "agency": "MODEE"},
}

AGENCY_AR = {
    "MoA": "وزارة الزراعة", "MWI": "وزارة المياه والري", "MODEE": "وزارة الاقتصاد الرقمي والريادة",
    "MOPIC": "وزارة التخطيط والتعاون الدولي", "ACC": "مؤسسة الإقراض الزراعي",
}

# task_id, name (English), name (Arabic), duration in days, predecessors (may be in another project)
# Cross-project dependencies on purpose: A3 needs W3 (water allocation plan), Y4 needs G3 (e-services platform).
# Overlapping scope on purpose: A2 ~ W3/W7 (water planning), G4 ~ Y4 (digitizing government services).
TASKS = [
    ("A1", "Program setup and PMU staffing", "إنشاء وحدة إدارة البرنامج وتعيين الكوادر", 90, ""),
    ("A2", "National rainwater harvesting plan", "إعداد الخطة الوطنية لحصاد مياه الأمطار", 180, "A1"),
    ("A3", "Design of rainwater harvesting structures", "تصميم منشآت حصاد مياه الأمطار", 120, "A2;W3"),
    ("A4", "Construction of rainwater harvesting structures", "إنشاء منشآت حصاد مياه الأمطار", 365, "A3"),
    ("A5", "Farmer training in climate-smart agriculture", "تدريب المزارعين على الزراعة الذكية مناخيًا", 240, "A1"),
    ("A6", "Launch of reimbursable grant facility", "إطلاق آلية المنح المستردة", 150, "A1"),
    ("A7", "Refurbishment of veterinary service centers", "تأهيل مراكز الخدمات البيطرية", 900, "A1"),
    ("A8", "Traceability system", "نظام التتبع", 700, "A6"),
    ("W1", "Program setup and PMU staffing", "إنشاء وحدة إدارة المشروع وتعيين الكوادر", 90, ""),
    ("W2", "Non-revenue water baseline and DMA design", "خط أساس الفاقد المائي وتصميم مناطق العدادات", 150, "W1"),
    ("W3", "Annual intersectoral water allocation plan", "خطة التوزيع المائي السنوية بين القطاعات", 180, "W1"),
    ("W4", "Network replacement and rehabilitation works", "أعمال استبدال الشبكات وتأهيلها", 540, "W2"),
    ("W5", "Plumber certification program for women", "برنامج اعتماد السبّاكات", 300, "W1"),
    ("W6", "Dam rehabilitation assessments", "تقييمات تأهيل السدود", 240, "W1"),
    ("W7", "Drought contingency plans", "خطط الطوارئ لمواجهة الجفاف", 200, "W3"),
    ("W8", "Utility performance improvement plan", "خطة تحسين أداء مرافق المياه", 365, "W2"),
    ("G1", "Program setup and PMU staffing", "إنشاء وحدة إدارة البرنامج وتعيين الكوادر", 90, ""),
    ("G2", "Personal data protection capacity building", "بناء القدرات في حماية البيانات الشخصية", 180, "G1"),
    ("G3", "Unified government e-services platform", "المنصة الموحدة للخدمات الحكومية الإلكترونية", 365, "G1"),
    ("G4", "Digitizing priority government services", "رقمنة الخدمات الحكومية ذات الأولوية", 300, "G3"),
    ("G5", "Digital ID integration", "ربط الهوية الرقمية", 240, "G3"),
    ("G6", "E-waste management plan", "خطة إدارة النفايات الإلكترونية", 300, "G1"),
    ("G7", "Citizen feedback system", "نظام ملاحظات المواطنين", 150, "G4"),
    ("G8", "Social impact assessments", "تقييمات الأثر الاجتماعي", 200, "G1"),
    ("Y1", "Project setup and PMU staffing", "إنشاء وحدة إدارة المشروع وتعيين الكوادر", 90, ""),
    ("Y2", "Digital skills training for youth", "تدريب الشباب على المهارات الرقمية", 365, "Y1"),
    ("Y3", "Tech hubs in governorates", "مراكز التكنولوجيا في المحافظات", 300, "Y1"),
    ("Y4", "Digitizing government-to-person services", "رقمنة الخدمات الحكومية المقدمة للمواطنين", 300, "Y1;G3"),
    ("Y5", "Startup grants", "منح الشركات الناشئة", 240, "Y1"),
    ("Y6", "Job matching platform", "منصة المواءمة الوظيفية", 200, "Y4"),
    ("Y7", "Online freelancing program", "برنامج العمل الحر عبر الإنترنت", 180, "Y2"),
    ("Y8", "Impact evaluation", "تقييم الأثر", 120, "Y6"),
]


def build_portfolio(reports):
    """Schedule every task with a forward pass (start = latest predecessor finish + 1 day)."""
    latest = reports.sort_values("report_date").groupby("project_id").tail(1).set_index("project_id")
    code_to_pid = {v["code"]: pid for pid, v in PROJECTS.items()}
    tasks = pd.DataFrame(TASKS, columns=["task_id", "task_name", "task_name_ar", "duration_days", "predecessors"])
    tasks["project_id"] = tasks["task_id"].str[0].map(code_to_pid)

    finish = {}
    pending = list(tasks.itertuples())
    starts, finishes = {}, {}
    while pending:  # predecessors may sit later in the list (cross-project), so loop until all scheduled
        for t in list(pending):
            preds = [p for p in t.predecessors.split(";") if p]
            if any(p not in finish for p in preds):
                continue
            project_start = latest.loc[t.project_id, "effectiveness_date"]
            start = max([project_start] + [finish[p] + pd.Timedelta(days=1) for p in preds])
            finish[t.task_id] = start + pd.Timedelta(days=t.duration_days - 1)
            starts[t.task_id], finishes[t.task_id] = start, finish[t.task_id]
            pending.remove(t)
    tasks["planned_start"] = tasks["task_id"].map(starts).dt.date
    tasks["planned_finish"] = tasks["task_id"].map(finishes).dt.date

    def status(row):
        s, f = pd.Timestamp(row.planned_start), pd.Timestamp(row.planned_finish)
        if f <= STATUS_DATE:
            return "Completed", 100
        if s > STATUS_DATE:
            return "Not started", 0
        return "In progress", round(100 * (STATUS_DATE - s).days / row.duration_days)

    tasks[["status", "pct_complete"]] = tasks.apply(lambda r: pd.Series(status(r)), axis=1)
    tasks["status_date"] = STATUS_DATE.date()

    # RACI: responsible = implementing agency, accountable = project director,
    # consulted = PMO, informed = planning ministry (sponsor side)
    tasks["responsible"] = tasks["project_id"].map(lambda p: PROJECTS[p]["agency"])
    tasks["accountable"] = "Project Director"
    tasks["consulted"] = "PMO"
    tasks["informed"] = "MOPIC"
    tasks["project_name"] = tasks["project_id"].map(latest["title"].str.extract(r"ISR - (.+?) - P\d")[0])
    cols = ["project_id", "project_name", "task_id", "task_name", "task_name_ar", "duration_days",
            "predecessors", "planned_start", "planned_finish", "status", "pct_complete", "status_date",
            "responsible", "accountable", "consulted", "informed"]
    return tasks[cols]


# ----------------------------------------------------------------------------
# 2. Claims: 50 claims in 10 reports (20 consistent, 20 contradicting, 10 not enough evidence)
# ----------------------------------------------------------------------------
MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر",
             "أكتوبر", "نوفمبر", "ديسمبر"]
RATING_AR = {"Highly Satisfactory": "مُرضٍ جدًا", "Satisfactory": "مُرضٍ",
             "Moderately Satisfactory": "مُرضٍ إلى حد ما", "Moderately Unsatisfactory": "غير مُرضٍ إلى حد ما"}
STATUS_AR = {"Completed": "اكتمل", "In Progress": "قيد التنفيذ", "In progress": "قيد التنفيذ",
             "Delayed": "متأخر", "Not Yet Due": "لم يحن موعده بعد", "Not started": "لم يبدأ"}

# Action-plan items used in the reports: (project, start of the English text in facts.csv, Arabic name)
ACTIONS = {
    "traceability": ("P167946", "Complete ToRs for conceptualization of traceability system",
                     "إعداد الشروط المرجعية لتصميم نظام التتبع"),
    "grm": ("P167946", "MOA to improve Program GRM", "تحسين آلية التظلمات في البرنامج"),
    "joneps": ("P167946", "Execution of all procurement transactions through JONEPS",
               "تنفيذ جميع عمليات الشراء عبر نظام الشراء الإلكتروني (JONEPS)"),
    "acc_regs": ("P167946", "ACC adopts up to date financial regulations",
                 "اعتماد أنظمة مالية محدّثة وفق المعايير الدولية للمحاسبة"),
    "data_protection": ("P180291", "Capacity building for the strengthening of personal data protection",
                        "بناء القدرات في حماية البيانات الشخصية"),
    "donors": ("P180291", "The PMU will facilitate donor coordination", "تنسيق وحدة إدارة البرنامج مع الجهات المانحة"),
    "ewaste": ("P180291", "E-Waste Management plan", "خطة إدارة النفايات الإلكترونية وإجراءات التشغيل القياسية"),
}

# Statements that no record covers -> "not_enough_evidence"
NO_RECORD = [
    "عقدت اللجنة التوجيهية ثلاثة اجتماعات خلال الفترة.",
    "تم تدريب 450 مزارعًا على الممارسات الجديدة خلال الفترة.",
    "بلغت نسبة رضا المستفيدين 87% وفق الاستبيان الأخير.",
    "تم توقيع 12 عقدًا مع موردين محليين خلال الفترة.",
    "انخفضت شكاوى المشتركين بنسبة 30% مقارنة بالفترة السابقة.",
    "أُطلقت حملة توعوية وصلت إلى 200 ألف مواطن.",
    "تم تعيين 15 موظفًا جديدًا في وحدة إدارة البرنامج.",
    "زار فريق المشروع 8 محافظات لمتابعة التنفيذ.",
    "تجاوز عدد مستخدمي المنصة 100 ألف مستخدم شهريًا.",
    "التحق 1,200 شاب ببرامج التدريب خلال الفترة.",
]

# report, project, [(kind, key, label)]; label: C = consistent, X = contradicting, N = not enough evidence
SPEC = [
    ("r01", "P167946", [("disbursed", None, "C"), ("closing", None, "X"), ("action_status", "traceability", "C"),
                        ("action_status", "grm", "X"), ("none", 0, "N")]),
    ("r02", "P167946", [("pct", None, "X"), ("rating", None, "C"), ("action_owner", "acc_regs", "C"),
                        ("task_finish", "A2", "X"), ("none", 1, "N")]),
    ("r03", "P167946", [("closing", None, "C"), ("rating", None, "X"), ("action_status", "joneps", "X"),
                        ("task_status", "A5", "C"), ("none", 2, "N")]),
    ("r04", "P176619", [("disbursed", None, "X"), ("pct", None, "C"), ("indicator", "Beneficiaries with access", "C"),
                        ("closing", None, "X"), ("none", 3, "N")]),
    ("r05", "P176619", [("rating", None, "C"), ("closing", None, "C"), ("indicator", "1.5 Women certified", "X"),
                        ("task_status", "W4", "X"), ("none", 4, "N")]),
    ("r06", "P180291", [("disbursed", None, "C"), ("pct", None, "X"), ("action_owner", "donors", "X"),
                        ("action_status", "data_protection", "C"), ("none", 5, "N")]),
    ("r07", "P180291", [("closing", None, "C"), ("rating", None, "X"), ("task_finish", "G3", "C"),
                        ("action_status", "ewaste", "X"), ("none", 6, "N")]),
    ("r08", "P180291", [("rating", None, "C"), ("task_status", "G4", "C"), ("disbursed", None, "X"),
                        ("task_finish", "G5", "X"), ("none", 8, "N")]),
    ("r09", "P170669", [("disbursed", None, "C"), ("closing_original", None, "X"), ("rating", None, "C"),
                        ("pct", None, "X"), ("none", 9, "N")]),
    ("r10", "P170669", [("pct", None, "C"), ("closing", None, "C"), ("rating", None, "X"),
                        ("task_finish", "Y4", "X"), ("none", 7, "N")]),
]


def date_ar(d):
    d = pd.Timestamp(d)
    return f"{d.day} {MONTHS_AR[d.month - 1]} {d.year}"


def make_claim(kind, key, label, pid, rep, facts, tasks):
    """Return (Arabic sentence, claimed value, true value, evidence file, evidence reference, error type)."""
    wrong = label == "X"
    ref = f"doc_id={rep.doc_id}"

    if kind == "disbursed":
        true = rep.disbursed_m
        val = round(true * 1.35 + 5, 2) if wrong else true
        return (f"بلغ إجمالي المبالغ المصروفة {val:,.2f} مليون دولار.", val, true,
                "reports.csv", f"{ref}; disbursed_m", "inflated amount" if wrong else None)
    if kind == "pct":
        true = rep.pct_disbursed
        val = round(true + 15, 1) if wrong else round(true, 1)
        return (f"وصلت نسبة الصرف إلى {val}% من إجمالي التمويل.", val, true,
                "reports.csv", f"{ref}; pct_disbursed", "inflated percentage" if wrong else None)
    if kind == "closing":
        true = pd.Timestamp(rep.rev_closing)
        val = true - pd.DateOffset(years=1) if wrong else true
        return (f"تاريخ إغلاق المشروع المعتمد هو {date_ar(val)}.", val.date(), true.date(),
                "reports.csv", f"{ref}; rev_closing", "wrong date" if wrong else None)
    if kind == "closing_original":  # an approved extension replaced this date: the report uses the old one
        val, true = pd.Timestamp(rep.orig_closing), pd.Timestamp(rep.rev_closing)
        return (f"يسير المشروع وفق الجدول للإغلاق في {date_ar(val)}.", val.date(), true.date(),
                "reports.csv", f"{ref}; orig_closing vs rev_closing",
                "outdated date (closing extended by an approved change)")
    if kind == "rating":
        true = rep.ip_curr
        val = {"Satisfactory": "Highly Satisfactory", "Moderately Satisfactory": "Satisfactory"}[true] if wrong else true
        return (f"تقييم تقدم التنفيذ في هذه الفترة «{RATING_AR[val]}».", val, true,
                "reports.csv", f"{ref}; ip_curr", "overstated rating" if wrong else None)
    if kind in ("action_status", "action_owner"):
        _, prefix, name_ar = ACTIONS[key]
        rows = facts[(facts.doc_id == rep.doc_id) & (facts.section == "action_plan")
                     & facts["item"].str.startswith(prefix)]
        assert len(rows), f"action not found: {prefix}"
        rec = dict(zip(rows.field, rows.value))
        if kind == "action_status":
            true = rec["status"]
            val = "Completed" if wrong else true
            assert not wrong or true != "Completed"
            return (f"إجراء «{name_ar}»: {STATUS_AR[val]}.", val, true, "facts.csv",
                    f"{ref}; action_plan; {prefix}; status", "premature completion" if wrong else None)
        true = rec["responsibility"]
        val = "MODEE" if wrong else true
        assert not wrong or true != val
        owner_ar = AGENCY_AR.get(val, val)
        return (f"الجهة المسؤولة عن «{name_ar}» هي {owner_ar}.", val, true, "facts.csv",
                f"{ref}; action_plan; {prefix}; responsibility", "wrong owner" if wrong else None)
    if kind == "indicator":
        rows = facts[(facts.doc_id == rep.doc_id) & (facts.section == "indicator")
                     & facts["item"].str.startswith(key) & (facts.field == "target")]
        assert len(rows), f"indicator not found: {key}"
        true = float(str(rows.value.iloc[0]).replace(",", ""))
        val = round(true * 1.45) if wrong else true
        name = {"Beneficiaries with access": "عدد المستفيدين من خدمات المياه المحسّنة",
                "1.5 Women certified": "عدد النساء المعتمدات في مهنة السباكة"}[key]
        return (f"المستهدف النهائي لمؤشر «{name}» هو {val:,.0f}.", val, true, "facts.csv",
                f"{ref}; indicator; {key}; target", "wrong target" if wrong else None)
    if kind == "task_finish":
        t = tasks.set_index("task_id").loc[key]
        true = pd.Timestamp(t.planned_finish)
        val = true - pd.DateOffset(months=4) if wrong else true
        return (f"من المتوقع إنجاز «{t.task_name_ar}» في {date_ar(val)}.", val.date(), true.date(),
                "demo_portfolio.csv", f"task_id={key}; planned_finish",
                "finish earlier than the schedule allows" if wrong else None)
    if kind == "task_status":
        t = tasks.set_index("task_id").loc[key]
        true = t.status
        val = ("Completed" if true != "Completed" else "Not started") if wrong else true
        return (f"حالة «{t.task_name_ar}»: {STATUS_AR[val]}.", val, true,
                "demo_portfolio.csv", f"task_id={key}; status", "wrong status" if wrong else None)
    if kind == "none":
        return (NO_RECORD[key], None, None, None, None, "no record")
    raise ValueError(kind)


def build_reports_and_claims(reports, facts, tasks):
    latest = reports.sort_values("report_date").groupby("project_id").tail(1).set_index("project_id")
    labels = {"C": "consistent", "X": "contradicting", "N": "not_enough_evidence"}
    out_dir = DATA / "arabic_reports"
    out_dir.mkdir(exist_ok=True)
    claims = []
    for report, pid, items in SPEC:
        rep = latest.loc[pid]
        rep_doc = rep.copy()
        rep_doc["doc_id"] = int(rep.doc_id)
        sentences = []
        for n, (kind, key, label) in enumerate(items, start=1):
            text, val, true, src, ref, err = make_claim(kind, key, label, pid, rep_doc, facts, tasks)
            sentences.append(text)
            claims.append({"claim_id": f"{report}_c{n}", "report_file": f"arabic_reports/{report}.txt",
                           "project_id": pid, "claim_text_ar": text, "claim_type": kind,
                           "claimed_value": val, "label": labels[label], "true_value": true,
                           "evidence_file": src, "evidence_ref": ref, "error_type": err,
                           "checked_by": ""})
        body = "\n".join(f"- {s}" for s in sentences)
        (out_dir / f"{report}.txt").write_text(
            f"تقرير حالة المشروع\n"
            f"المشروع: {PROJECTS[pid]['name_ar']} ({pid})\n"
            f"فترة التقرير: {PERIOD_AR}\n"
            f"الجهة المنفذة: {AGENCY_AR[PROJECTS[pid]['agency']]}\n\n"
            f"ملخص الوضع خلال الفترة:\n{body}\n\n"
            f"أعدّه: مدير المشروع، بتاريخ {date_ar(STATUS_DATE)}\n",
            encoding="utf-8")
    return pd.DataFrame(claims)


# ----------------------------------------------------------------------------
# 3. Page images: simulate PDFs exported as pictures (input for feature 1, computer vision)
# ----------------------------------------------------------------------------
IMAGE_DOCS = 8            # the 4 demo projects + 2 Egypt + 2 Morocco
PAGES_PER_DOC = 4
VARIANTS = ["clean", "blurred", "rotated", "low_res"]


def degrade(img, variant):
    if variant == "blurred":
        return img.filter(ImageFilter.GaussianBlur(1.6))
    if variant == "rotated":
        return img.rotate(3, expand=True, fillcolor="white")
    if variant == "low_res":
        small = img.resize((img.width // 3, img.height // 3))
        return small.resize(img.size)
    return img


def make_page_images(reports):
    cache = Path(__file__).parent / ".cache" / "pdf"
    cache.mkdir(parents=True, exist_ok=True)
    out = DATA / "page_images"
    out.mkdir(exist_ok=True)

    recent = reports.dropna(subset=["pdf_url"]).sort_values("report_date")
    docs = [recent[recent.project_id == p].iloc[-1] for p in PROJECTS]
    for country in ("Egypt", "Morocco"):
        docs += [row for _, row in recent[recent.country == country].tail(2).iterrows()]

    rows, n = [], 0
    for doc in docs[:IMAGE_DOCS]:
        pdf_path = cache / f"{doc.doc_id}.pdf"
        if not pdf_path.exists():
            pdf_path.write_bytes(requests.get(doc.pdf_url, timeout=120).content)
        pdf = pymupdf.open(pdf_path)
        for page_no in range(min(PAGES_PER_DOC, len(pdf))):
            page = pdf[page_no]
            variant = VARIANTS[n % len(VARIANTS)]
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            name = f"{doc.doc_id}_p{page_no + 1}_{variant}.png"
            degrade(img, variant).save(out / name, optimize=True)
            # free labels from the text layer: the true text and where the tables are (in pixels at 150 dpi)
            scale = 150 / 72
            tables = [[round(v * scale) for v in t.bbox] for t in page.find_tables().tables]
            rows.append({"image_file": name, "doc_id": doc.doc_id, "project_id": doc.project_id,
                         "country": doc.country, "page": page_no + 1, "variant": variant,
                         "n_tables": len(tables), "table_bboxes_px": json.dumps(tables),
                         "bboxes_match_image": variant != "rotated",  # rotation moves the tables
                         "true_text": " ".join(page.get_text().split())})
            n += 1
    index = pd.DataFrame(rows)
    index.to_csv(out / "index.csv", index=False)
    return index


def main():
    reports = pd.read_csv(DATA / "reports.csv", parse_dates=["report_date", "effectiveness_date"])
    facts = pd.read_csv(DATA / "facts.csv")
    tasks = build_portfolio(reports)
    tasks.to_csv(DATA / "demo_portfolio.csv", index=False)
    claims = build_reports_and_claims(reports, facts, tasks)
    claims.to_csv(DATA / "test_claims.csv", index=False)
    print(f"demo_portfolio.csv: {len(tasks)} tasks in {tasks.project_id.nunique()} projects")
    print(f"arabic_reports/: {claims.report_file.nunique()} reports")
    print(f"test_claims.csv: {len(claims)} claims -> {claims.label.value_counts().to_dict()}")
    images = make_page_images(reports)
    print(f"page_images/: {len(images)} images -> {images.variant.value_counts().to_dict()}, "
          f"{int((images.n_tables > 0).sum())} pages with tables")


if __name__ == "__main__":
    main()
