"""LLM calls made during a scored run, from the client's spend ledger. Writes <result>_stats.json.

    python -m nlp.scripts.llm_stats nlp/results/<result>.json

The window is the run's start (time_utc in the result) to the result file's save time (its name's stamp).
Cached answers are not in the ledger: only calls that were sent and billed.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from nlp.llm.client import CACHE_DIR, LEDGER


def main(path: str) -> dict:
    result_path = Path(path)
    run = json.loads(result_path.read_text(encoding="utf-8"))
    stamp = result_path.stem.rsplit("_", 1)[1]
    end = datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc).isoformat(timespec="seconds")
    start = run["time_utc"]
    ledger = CACHE_DIR / LEDGER
    lines = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()] if ledger.exists() else []
    calls = [x for x in lines if start <= x["time_utc"] <= end]
    out = {"what": "LLM calls sent during this run, from nlp/cache/llm/ledger.jsonl (cached answers are not counted)",
           "window_utc": [start, end], "models": sorted({x["model"] for x in calls}), "calls": len(calls),
           "input_tokens": sum(x["input_tokens"] for x in calls), "output_tokens": sum(x["output_tokens"] for x in calls),
           "cost_usd": round(sum(x["cost_usd"] for x in calls), 6)}
    result_path.with_name(result_path.stem + "_stats.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
