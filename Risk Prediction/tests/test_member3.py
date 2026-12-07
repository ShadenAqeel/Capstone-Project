# Member 3 checks: python -m pytest tests/test_member3.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conflicts import critical_path, find_conflicts, load_tasks, schedule
from risk import predict_risk
from what_if import numbers_in, what_if


def test_schedule_gives_the_planned_dates():
    s = schedule(load_tasks())
    assert (s["start"] == s["planned_start"]).all()
    assert (s["finish"] == s["planned_finish"]).all()


def test_youth_finishes_after_closing_because_of_g3():
    s = schedule(load_tasks())
    assert critical_path(s, "P170669") == ["G1", "G3", "Y4", "Y6", "Y8"]
    over = [c for c in find_conflicts("P170669") if c["type"] == "beyond_closing"]
    assert over and over[0]["days_over"] == 98 and over[0]["other_project"] == "P180291"


def test_g3_delay_moves_the_youth_project():
    r = what_if("P180291", {"task": "G3", "delay_days": 90})
    moved = {a["task"]: a["moved_days"] for a in r["affected_tasks"]}
    assert moved["Y8"] == 90 and "P170669" in r["affected_projects"]
    assert r["projects"]["P170669"]["days_over_closing_after"] == 98 + 90


def test_two_months_instead_of_four():
    r = what_if("P170669", {"task": "Y8", "duration_days": 60})
    assert r["projects"]["P170669"]["days_late"] == 98 - 60
    assert r["recommendations"]


def test_no_change_same_risk():
    # Y8 with its planned 120 days = no change
    r = what_if("P170669", {"task": "Y8", "duration_days": 120})
    i = r["projects"]["P170669"]
    assert i["finish_before"] == i["finish_after"] and i["risk_before"] == i["risk_after"]


def test_risk_is_a_probability():
    r = predict_risk("P167946")
    assert 0 <= r["probability"] <= 1 and len(r["top_factors"]) <= 3


def test_number_checker_reads_arabic_digits():
    assert numbers_in("تمديد ٩٨ يومًا و 1,250 دولار") == {98.0, 1250.0}
