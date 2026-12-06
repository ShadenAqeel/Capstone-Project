"""Before and after one round of changes: hybrid labeled, llm-v1 + hybrid end to end, llm-v1 extraction, per set.

    python -m nlp.scripts.round_compare --out part1_comparison \
        --before dev=r3,rC,rC dev_hard=r3,rC,rC dev_probe=r3,rC,rC dev_probe2=pa,rC,rC --after p1

Each set=L,E,X names the label prefixes of the runs before the round: L for <L>-hybrid (labeled), E for
<E>-system-llm-hybrid (end to end), X for <X>-llm-v1 (extraction). --after gives one prefix for all three. The newest
result file of each label is read. dev_hard is reported for part B only (reports d11-d20; part A chose every
threshold), through nlp.scripts.by_part. Also per set and mode: the gold none claims that got a verdict other than
not_enough_evidence, and every claim whose verdict changed (ids and labels only, no sentence).
Writes nlp/results/<out>.json; changes no method and no setting.
"""
import argparse
import json

from nlp.data import REPO_ROOT
from nlp.evalkit.run import repo_state
from nlp.scripts.by_part import split

RESULTS = REPO_ROOT / "nlp" / "results"
NEE = "not_enough_evidence"


def newest(which: str, label: str):
    files = sorted(p for p in RESULTS.glob(f"{which}_{label}_2*.json")
                   if not p.stem.endswith(("_by_part", "_evidence", "_stats", "_excluding")))
    if not files:
        raise SystemExit(f"no {which} result for {label}")
    return files[-1]


def part_b_ids(which: str) -> set[str] | None:
    if which != "dev_hard":
        return None
    from nlp.data import read_csv
    return {r["claim_id"] for r in read_csv(REPO_ROOT / "nlp" / which / "dev_claims.csv") if r["part"] == "B"}


def verification(which: str, label: str) -> dict:
    path = newest(which, label)
    run = json.loads(path.read_text(encoding="utf-8"))
    keep = part_b_ids(which)
    details = [d for d in run["verification_details"] if keep is None or d["claim_id"] in keep]
    if keep is None:
        v = run["verification"]
        scores = {k: v[k] for k in ("n", "accuracy", "macro_f1", "recall_contradicting")}
    else:
        scores = split(path)["B"]["verification"]
    by_type: dict[str, list[int]] = {}
    for d in details:
        by_type.setdefault(d["claim_type"], []).append(int(d["predicted"] == d["gold"]))
    none = [d["claim_id"] for d in details if d["claim_type"] == "none" and d["predicted"] != NEE]
    return {"file": path.name, "commit": run["repo"]["commit"], "dirty": run["repo"]["dirty"], **scores,
            "correct": f"{sum(d['predicted'] == d['gold'] for d in details)}/{len(details)}",
            "by_type": {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_type.items())},
            "gold_none_not_nee": f"{len(none)}/{sum(d['claim_type'] == 'none' for d in details)}",
            "gold_none_not_nee_ids": none, "_details": {d["claim_id"]: d for d in details}}


def extraction(which: str, label: str) -> dict:
    path = newest(which, label)
    run = json.loads(path.read_text(encoding="utf-8"))
    keep = part_b_ids(which)
    if keep is not None:
        b = split(path)["B"]
        return {"file": path.name, "commit": run["repo"]["commit"], "dirty": run["repo"]["dirty"],
                "part": "B", "type_and_value_correct": b["extraction_type_and_value_correct"]}
    e = run["extraction"]
    m = e["matched"]
    return {"file": path.name, "commit": run["repo"]["commit"], "dirty": run["repo"]["dirty"],
            "detection": e["detection"], "type": f"{round(e['field_accuracy']['type'] * m)}/{m}",
            "value": f"{round(e['field_accuracy']['value'] * m)}/{m}",
            "all_fields": f"{round(e['all_fields_correct']['matched'] * m)}/{m}"}


def changed(before: dict, after: dict) -> list[dict]:
    out = []
    for cid, a in after["_details"].items():
        b = before["_details"].get(cid)
        if b is not None and b["predicted"] != a["predicted"]:
            out.append({"claim_id": cid, "claim_type": a["claim_type"], "gold": a["gold"],
                        "before": b["predicted"], "after": a["predicted"]})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", nargs="+", required=True, help="set=labeled,end_to_end,extraction prefixes")
    p.add_argument("--after", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out: dict = {"what": "before and after: hybrid labeled, llm-v1 + hybrid end to end, llm-v1 extraction; "
                         "dev_hard is part B only", "after_prefix": a.after, "sets": {}}
    for spec in a.before:
        which, _, prefixes = spec.partition("=")
        lab, e2e, ext = prefixes.split(",")
        block: dict = {}
        for mode, before_label, after_label in (("labeled", f"{lab}-hybrid", f"{a.after}-hybrid"),
                                                ("end_to_end", f"{e2e}-system-llm-hybrid", f"{a.after}-system-llm-hybrid")):
            b, f = verification(which, before_label), verification(which, after_label)
            block[mode] = {"changed_verdicts": changed(b, f),
                           "before": {k: v for k, v in b.items() if k != "_details"},
                           "after": {k: v for k, v in f.items() if k != "_details"}}
        block["llm_v1_extraction"] = {"before": extraction(which, f"{ext}-llm-v1"),
                                      "after": extraction(which, f"{a.after}-llm-v1")}
        out["sets"][which] = block
    out["repo"] = repo_state()
    target = RESULTS / f"{a.out}.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved: {target}")


if __name__ == "__main__":
    main()
