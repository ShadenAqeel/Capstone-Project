# Member 3 - feature 6: what-if scenarios + recommendations
#
#   python what_if.py      runs the demo scenarios and saves results/what_if_demo.json
#
# what_if(project, change), the change can be:
#   {"task": "G3", "delay_days": 90}        a task finishes 90 days late
#   {"task": "Y8", "duration_days": 60}     a task takes 60 days instead of its plan (2 months instead of 4)
#   {"finish_by": "2027-02-28"}             the sponsor wants the project done by this date
# Steps: re-run the schedule -> critical path -> affected tasks and projects -> risk model again
#        -> recommendations. The LLM only writes the results we already computed. A checker rejects
#        its text if it has a number that is not in the results, and then we use fixed templates.
# Risk: risk_before and risk_after both move the closing date to the end of the schedule,
#       so the only difference is the change. risk_reported is the last report as it is.

import json
import os
import re
from pathlib import Path

import pandas as pd
import requests

from conflicts import closing_dates, critical_path, find_conflicts, load_tasks, schedule
from risk import latest_report, predict_risk

RESULTS = Path(__file__).parent / "results"
STATUS_DATE = pd.Timestamp("2025-03-31")  # "today" in the demo portfolio
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")


# ---------- 1. risk inputs after the change ----------

def risk_changes(project, new_closing, deadline_changed):
    """Turn the change into new values for the risk model.
    - a delay: the project needs an extension, so closing_extended_days goes up.
      The time used at the report date stays the same until a new closing date is approved.
    - a new deadline from the sponsor: the % of time used is calculated again."""
    row = latest_report(project)
    orig = pd.to_datetime(row["orig_closing"])
    out = {}
    if not pd.isna(orig):
        out["closing_extended_days"] = max(0, (new_closing - orig).days)
    if deadline_changed:
        eff = pd.to_datetime(row["effectiveness_date"])
        rep = pd.to_datetime(row["report_date"])
        if not pd.isna(eff) and not pd.isna(rep):
            used = (rep - eff).days
            total = max(1, (new_closing - eff).days)
            out["time_elapsed_pct"] = round(used / total * 100, 1)
    return out


# ---------- 2. recommendations ----------

def template_recommendations(res):
    rec = []
    for p, info in res["projects"].items():
        gap = info["days_late"]
        if gap <= 0:
            continue
        open_cp = info["critical_path_open"]
        if len(open_cp) >= 1:
            longest = open_cp[0]
            for t in open_cp:
                if t["duration_days"] > longest["duration_days"]:
                    longest = t
            rec.append(f"{p}: ضغط الجدول (Crashing) بإضافة موارد لتقصير المسار الحرج {gap} يومًا، "
                       f"وأطول مهمة مفتوحة عليه {longest['task']} ({longest['duration_days']} يومًا).")
        if len(open_cp) >= 2:
            a = open_cp[0]["task"]
            b = open_cp[1]["task"]
            rec.append(f"{p}: التنفيذ المتوازي (Fast-tracking) ببدء {b} قبل انتهاء {a}، "
                       f"والمطلوب تداخل {gap} يومًا على الأقل.")
        not_started = []
        for t in open_cp:
            if t["status"] == "Not started":
                not_started.append(t)
        if len(not_started) > 0:
            t = not_started[-1]
            rec.append(f"{p}: تقليص النطاق بمراجعة {t['task']} ({t['name']}) لأنها لم تبدأ بعد.")
        rec.append(f"{p}: إذا لم يكفِ ذلك، طلب تغيير رسمي لتمديد الإغلاق {gap} يومًا.")

    if len(rec) == 0:
        return ["لا يلزم تغيير: كل المشاريع المتأثرة تنتهي قبل مواعيدها."]
    others = []
    for p in res["affected_projects"]:
        if p != res["project"]:
            others.append(p)
    if len(others) > 0:
        rec.append(f"التنسيق مع مالكي المشاريع المتأثرة ({', '.join(others)}) قبل اعتماد التغيير.")
    return rec


def numbers_in(text):
    # all the numbers in a text (Arabic digits too)
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    numbers = set()
    for n in re.findall(r"\d[\d,]*\.?\d*", text):
        numbers.add(float(n.replace(",", "")))
    return numbers


def llm_recommendations(res):
    """Claude writes 3 short recommendations from the computed results only.
    Returns None if there is no API key or the check fails."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None

    facts = {}
    for k in ["project", "change", "projects", "affected_tasks", "affected_projects"]:
        facts[k] = res[k]
    facts_text = json.dumps(facts, ensure_ascii=False, default=str)
    prompt = ("أنت مستشار في مكتب إدارة المشاريع. هذه نتائج محسوبة لسيناريو 'ماذا لو':\n"
              f"{facts_text}\n"
              "اكتب 3 توصيات قصيرة بالعربية، سطر لكل توصية، من بين: ضغط الجدول، التنفيذ المتوازي، تقليص النطاق، "
              "أو تمديد الإغلاق. استخدم الأرقام الموجودة فوق فقط، ولا تحسب ولا تخترع أي رقم جديد.")
    try:
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=60,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                   "content-type": "application/json"},
                          json={"model": LLM_MODEL, "max_tokens": 500,
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        text = r.json()["content"][0]["text"]
    except Exception as e:
        print("LLM call failed, using templates:", e)
        return None

    # number checker: every number in the text must be in the results
    allowed = numbers_in(facts_text) | {1.0, 2.0, 3.0}
    bad = numbers_in(text) - allowed
    if bad:
        print("LLM text rejected, numbers not in the results:", bad)
        return None
    lines = []
    for line in text.splitlines():
        if line.strip():
            lines.append(line.strip("-• ").strip())
    return lines


# ---------- 3. main function ----------

def what_if(project, change):
    """-> {affected, new_risk, recommendations, ...}"""
    tasks = load_tasks()
    closing = closing_dates()
    before = schedule(tasks)

    # the schedule after the change
    sched_changes = {}
    if "task" in change:
        task_change = dict(change)
        del task_change["task"]
        sched_changes[change["task"]] = task_change
    after = schedule(tasks, sched_changes)

    if "finish_by" in change:
        deadline = pd.to_datetime(change["finish_by"])
    else:
        deadline = closing[project]

    # tasks that moved
    moved = after[after["moved_days"] != 0]
    affected = []
    for t in moved.itertuples():
        affected.append({"task": t.task_id, "project": t.project_id, "name": t.task_name,
                         "finish_before": str(t.planned_finish.date()), "finish_after": str(t.finish.date()),
                         "moved_days": int(t.moved_days)})
    affected_projects = sorted(set(moved["project_id"]) | {project})

    # for every affected project: finish, closing, critical path, risk before and after
    projects = {}
    for p in affected_projects:
        rows = tasks["project_id"] == p
        f_before = before.loc[rows, "finish"].max()
        f_after = after.loc[rows, "finish"].max()
        new_deadline = (p == project and "finish_by" in change)
        due = deadline if p == project else closing[p]
        path = critical_path(after, p)

        # closing date used by the risk model, before and after (same rule for both)
        closing_before = max(closing[p], f_before)
        if new_deadline:
            closing_after = deadline
        else:
            closing_after = max(closing[p], f_after)

        open_tasks = []
        for t in path:
            if after.loc[t, "status"] != "Completed":
                open_tasks.append({"task": t, "name": after.loc[t, "task_name"],
                                   "project": after.loc[t, "project_id"], "status": after.loc[t, "status"],
                                   "duration_days": int(after.loc[t, "duration_now"])})

        projects[p] = {
            "finish_before": str(f_before.date()),
            "finish_after": str(f_after.date()),
            "deadline": str(due.date()),
            "closing_date": str(closing[p].date()),
            "days_late": int((f_after - due).days),
            "days_over_closing_before": max(0, int((f_before - closing[p]).days)),
            "days_over_closing_after": max(0, int((f_after - closing[p]).days)),
            "critical_path": path,
            "critical_path_open": open_tasks,
            "risk_reported": predict_risk(p)["probability"],
            "risk_before": predict_risk(p, risk_changes(p, closing_before, False))["probability"],
            "risk_after": predict_risk(p, risk_changes(p, closing_after, new_deadline))["probability"],
        }

    # new date conflicts after the change
    new_conflicts = []
    for p in affected_projects:
        for c in find_conflicts(p, sched=after):
            if c["type"] in ("date_conflict", "beyond_closing"):
                new_conflicts.append(c)

    res = {
        "project": project, "change": change, "status_date": str(STATUS_DATE.date()),
        "projects": projects, "affected_tasks": affected, "affected_projects": affected_projects,
        "new_conflicts": new_conflicts,
    }
    res["affected"] = affected
    res["new_risk"] = {}
    for p in projects:
        res["new_risk"][p] = projects[p]["risk_after"]

    llm = llm_recommendations(res)
    if llm:
        res["recommendations"] = llm
        res["recommendations_by"] = "llm (number-checked)"
    else:
        res["recommendations"] = template_recommendations(res)
        res["recommendations_by"] = "templates"
    return res


DEMO = [
    ("P180291", {"task": "G3", "delay_days": 90}),        # the e-services platform is 3 months late
    ("P170669", {"task": "Y8", "duration_days": 60}),     # sponsor: impact evaluation in 2 months instead of 4
    ("P170669", {"finish_by": "2027-02-28"}),             # sponsor: finish by the current closing date
]

if __name__ == "__main__":
    out = []
    for project, change in DEMO:
        r = what_if(project, change)
        out.append(r)
        print(f"\n=== {project} {change}")
        for p, i in r["projects"].items():
            print(f"{p}: finish {i['finish_before']} -> {i['finish_after']} (due {i['deadline']}, "
                  f"{i['days_late']} days late) | risk {i['risk_before']} -> {i['risk_after']} | "
                  f"critical path {' > '.join(i['critical_path'])}")
        moved_list = []
        for a in r["affected_tasks"]:
            moved_list.append((a["task"], a["moved_days"]))
        print("moved tasks:", moved_list)
        for line in r["recommendations"]:
            print("  *", line)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "what_if_demo.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
