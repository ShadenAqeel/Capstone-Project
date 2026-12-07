# Member 3 - feature 5: conflicts with other projects
#
#   python conflicts.py            conflicts for the 4 demo projects + scope-overlap check
#   python conflicts.py P170669    conflicts for one project
#
# (a) dates: we build a graph of the tasks in data/demo_portfolio.csv (networkx).
#     A task starts the day after its last predecessor finishes, also across projects. We look for:
#       - dependencies on another project (a delay there moves a date here)
#       - broken dates (a task now starts later than planned, after a change in what_if)
#       - a project that finishes after its closing date
# (b) scope: two tasks in different projects that do the same thing.
#     AI: multilingual sentence embeddings of the task names (English + Arabic).
#     Baseline: keyword match (the two names share a word).

import json
import re
import sys
from pathlib import Path

import networkx as nx
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ONE_DAY = pd.Timedelta(days=1)
TOP_K = 5  # how many overlap pairs we show to check by hand

# every project has its own setup task, so this is not a real overlap
GENERIC_TASKS = ["setup and PMU staffing"]
STOPWORDS = {"and", "of", "for", "the", "in", "to", "a", "on", "plan", "plans", "program", "system",
             "services", "service"}

# overlaps we put in the demo data on purpose, used to check the result
DESIGNED_OVERLAPS = {("A2", "W3"), ("A2", "W7"), ("G4", "Y4")}


# ---------- 1. data ----------

def load_tasks():
    df = pd.read_csv(DATA / "demo_portfolio.csv")
    df["predecessors"] = df["predecessors"].fillna("")
    df["planned_start"] = pd.to_datetime(df["planned_start"])
    df["planned_finish"] = pd.to_datetime(df["planned_finish"])
    df["status_date"] = pd.to_datetime(df["status_date"])
    return df.set_index("task_id", drop=False)


def closing_dates():
    # the last revised closing date of each project, from the status reports
    reports = pd.read_csv(DATA / "reports.csv").sort_values("report_date")
    last = reports.groupby("project_id").last()
    return pd.to_datetime(last["rev_closing"]).to_dict()


def build_graph(tasks):
    g = nx.DiGraph()
    for t in tasks.itertuples():
        g.add_node(t.task_id)
        for pred in t.predecessors.split(";"):
            if pred != "":
                g.add_edge(pred, t.task_id)
    return g


# ---------- 2. schedule ----------

def schedule(tasks, changes=None):
    """Forward pass over the graph.
    changes = {task_id: {"delay_days": n}} or {task_id: {"duration_days": n}}.
    Completed tasks keep their dates. Returns the tasks with start, finish and moved_days."""
    if changes is None:
        changes = {}
    g = build_graph(tasks)
    start = {}
    finish = {}
    duration = {}

    for tid in nx.topological_sort(g):  # predecessors always come first
        t = tasks.loc[tid]
        change = changes.get(tid, {})
        d = int(change.get("duration_days", t.duration_days))
        preds = list(g.predecessors(tid))

        if t.status == "Completed":
            s = t.planned_start
            f = t.planned_finish
        else:
            if len(preds) == 0:
                s = t.planned_start
            else:
                s = max(finish[p] for p in preds) + ONE_DAY
            f = s + pd.Timedelta(days=d - 1)
            f = f + pd.Timedelta(days=int(change.get("delay_days", 0)))

        start[tid] = s
        finish[tid] = f
        duration[tid] = d

    out = tasks.copy()
    out["start"] = pd.Series(start)
    out["finish"] = pd.Series(finish)
    out["duration_now"] = pd.Series(duration)
    out["moved_days"] = (out["finish"] - out["planned_finish"]).dt.days
    out["start_moved_days"] = (out["start"] - out["planned_start"]).dt.days
    return out


def critical_path(sched, project):
    """The chain of tasks that sets the project's finish date (it can pass through another project)."""
    g = build_graph(sched)
    last = sched[sched["project_id"] == project]["finish"].idxmax()
    path = [last]
    while True:
        preds = list(g.predecessors(path[-1]))
        if len(preds) == 0:
            break
        # the predecessor that finishes last is the one that drives the date
        driver = preds[0]
        for p in preds:
            if sched.loc[p, "finish"] > sched.loc[driver, "finish"]:
                driver = p
        if sched.loc[driver, "finish"] + ONE_DAY < sched.loc[path[-1], "start"]:
            break  # there is free time, so it does not drive the date
        path.append(driver)
    path.reverse()
    return path


# ---------- 3. scope overlap ----------

def is_generic(name):
    for w in GENERIC_TASKS:
        if w in name:
            return True
    return False


def keywords(name):
    words = set()
    for w in re.findall(r"[a-z]+", name.lower()):
        if w not in STOPWORDS:
            words.add(w)
    return words


def keyword_score(a, b):
    wa = keywords(a)
    wb = keywords(b)
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


def similarity_matrix(texts):
    # pretrained embeddings if installed, if not TF-IDF on character n-grams
    try:
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer(EMB_MODEL).encode(texts, normalize_embeddings=True)
        return cosine_similarity(emb), f"embeddings ({EMB_MODEL})"
    except Exception:
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
        return cosine_similarity(X), "tfidf char n-grams (fallback: sentence-transformers not installed)"


def overlap_pairs(tasks):
    """Every pair of tasks from two different projects, with the AI score and the keyword score."""
    t = tasks[~tasks["task_name"].apply(is_generic)].reset_index(drop=True)
    texts = (t["task_name"] + " | " + t["task_name_ar"]).tolist()
    sim, method = similarity_matrix(texts)

    rows = []
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            if t.loc[i, "project_id"] == t.loc[j, "project_id"]:
                continue
            a, b = sorted([t.loc[i, "task_id"], t.loc[j, "task_id"]])
            rows.append({
                "task_a": a, "task_b": b,
                "project_a": tasks.loc[a, "project_id"], "project_b": tasks.loc[b, "project_id"],
                "name_a": tasks.loc[a, "task_name"], "name_b": tasks.loc[b, "task_name"],
                "ai_score": round(float(sim[i, j]), 3),
                "keyword_score": round(keyword_score(t.loc[i, "task_name"], t.loc[j, "task_name"]), 3),
                "designed": (a, b) in DESIGNED_OVERLAPS,
            })
    pairs = pd.DataFrame(rows).sort_values("ai_score", ascending=False).reset_index(drop=True)
    return pairs, method


def evaluate_overlaps():
    # how many of the designed overlaps each method puts in its top 5
    pairs, method = overlap_pairs(load_tasks())
    res = {"method": method, "pairs_checked": len(pairs),
           "designed_overlaps": len(DESIGNED_OVERLAPS), "top_k": TOP_K}

    for col, name in [("ai_score", "ai"), ("keyword_score", "keyword_baseline")]:
        top = pairs.sort_values([col, "task_a"], ascending=[False, True]).head(TOP_K)
        found = int(top["designed"].sum())
        res[name] = {
            "found_in_top_k": found,
            "precision_at_k": round(found / TOP_K, 2),
            "recall_at_k": round(found / len(DESIGNED_OVERLAPS), 2),
            "pairs_with_score_above_0": int((pairs[col] > 0).sum()),
            "top_k": top[["task_a", "task_b", "name_a", "name_b", col, "designed"]].to_dict("records"),
        }

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "conflicts_eval.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res


# ---------- 4. main function ----------

def find_conflicts(project, changes=None, sched=None):
    """-> list of conflicts for one project: [{other_project, type, detail, ...}].
    changes: same as schedule()."""
    tasks = load_tasks()
    if sched is None:
        sched = schedule(tasks, changes)
    g = build_graph(tasks)
    closing = closing_dates()
    mine = set(tasks[tasks["project_id"] == project].index)
    out = []

    # 1. dependencies on another project, and broken dates
    for a, b in g.edges():
        pa = tasks.loc[a, "project_id"]
        pb = tasks.loc[b, "project_id"]
        if pa == pb:
            continue
        if a not in mine and b not in mine:
            continue
        free_days = (sched.loc[b, "start"] - sched.loc[a, "finish"]).days - 1
        other = pb if a in mine else pa
        item = {"other_project": other, "type": "dependency", "from_task": a, "to_task": b,
                "free_days": free_days,
                "detail": f"{b} ({pb}) starts after {a} ({pa}) finishes on {sched.loc[a, 'finish'].date()}",
                "owner": tasks.loc[a, "responsible"]}
        if tasks.loc[a, "status"] == "Completed":
            item["detail"] += " (already done, no risk now)"
        late = int(sched.loc[b, "start_moved_days"])
        if late > 0:
            item["type"] = "date_conflict"
            item["detail"] = (f"{b} ({pb}) planned to start {tasks.loc[b, 'planned_start'].date()}, "
                              f"now starts {sched.loc[b, 'start'].date()} ({late} days late) because of {a} ({pa})")
        out.append(item)

    # 2. the project finishes after its closing date
    finish = sched.loc[list(mine), "finish"].max()
    if project in closing and finish > closing[project]:
        path = critical_path(sched, project)
        days_over = int((finish - closing[project]).days)
        others = sorted({tasks.loc[t, "project_id"] for t in path} - {project})
        out.append({"other_project": others[0] if others else None, "type": "beyond_closing",
                    "days_over": days_over, "critical_path": path,
                    "detail": f"last task finishes {finish.date()}, closing date is {closing[project].date()} "
                              f"({days_over} days over). Critical path: {' > '.join(path)}",
                    "owner": tasks.loc[path[-1], "accountable"]})

    # 3. scope overlap (top pairs of the whole portfolio that include this project)
    pairs, method = overlap_pairs(tasks)
    for p in pairs.head(TOP_K).itertuples():
        if p.project_a == project:
            my_task, other_task = p.task_a, p.task_b
        elif p.project_b == project:
            my_task, other_task = p.task_b, p.task_a
        else:
            continue
        out.append({"other_project": tasks.loc[other_task, "project_id"], "type": "scope_overlap",
                    "tasks": [my_task, other_task], "similarity": p.ai_score, "method": method,
                    "detail": f"'{tasks.loc[my_task, 'task_name']}' looks like "
                              f"'{tasks.loc[other_task, 'task_name']}' (similarity {p.ai_score}). Check by hand.",
                    "owner": "PMO"})
    return out


if __name__ == "__main__":
    projects = sys.argv[1:]
    if len(projects) == 0:
        projects = ["P167946", "P176619", "P180291", "P170669"]
    for pid in projects:
        print(f"\n=== {pid}")
        for c in find_conflicts(pid):
            print(f"- [{c['type']}] {c['detail']}")
    ev = evaluate_overlaps()
    print(f"\nscope overlap ({ev['method']}), designed overlaps found in top {TOP_K}:"
          f" AI {ev['ai']['found_in_top_k']}/{ev['designed_overlaps']},"
          f" keyword {ev['keyword_baseline']['found_in_top_k']}/{ev['designed_overlaps']}")
