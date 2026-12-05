"""
build_data.py - Member 1: download, parse and clean the real World Bank data.

Run:  python build_data.py
Out:  data/projects.csv, data/reports.csv, data/facts.csv
      (raw downloads are cached in .cache/ so re-runs are fast; safe to delete)

Sources (public, no login):
  - Projects API:  https://search.worldbank.org/api/v2/projects
  - Documents API: https://search.worldbank.org/api/v2/wds  (status reports = ISRs)
"""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

COUNTRIES = {"JO": "Jordan", "EG": "Egypt", "MA": "Morocco"}
ISR_TYPE = "Implementation Status and Results Report"
API = "https://search.worldbank.org/api/v2"

ROOT = Path(__file__).parent
CACHE = ROOT / ".cache"
DATA = ROOT / "data"


# ----------------------------------------------------------------------------
# 1. Download
# ----------------------------------------------------------------------------
def get_json(url, params, tries=3):
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2)


def list_isrs():
    """Metadata of every ISR for the three countries."""
    rows = []
    for code in COUNTRIES:
        offset = 0
        while True:
            d = get_json(f"{API}/wds", {
                "format": "json", "countrycode": code, "docty_exact": ISR_TYPE,
                "fl": "docdt,display_title,projectid,txturl,pdfurl,repnb",
                "rows": 500, "os": offset,
            })
            docs = [v for v in d["documents"].values() if isinstance(v, dict) and "id" in v]
            for v in docs:
                rows.append({
                    "doc_id": v["id"], "country": COUNTRIES[code],
                    "project_id": v.get("projectid"), "report_no": v.get("repnb"),
                    "report_date": (v.get("docdt") or "")[:10],
                    "title": " ".join((v.get("display_title") or "").split()),
                    "txt_url": v.get("txturl"), "pdf_url": v.get("pdfurl"),
                })
            offset += len(docs)
            if not docs or offset >= int(d["total"]):
                break
    return pd.DataFrame(rows)


def download_text(row):
    """Download one ISR text file into the cache (skips files already cached)."""
    path = CACHE / "isr_txt" / f"{row.doc_id}.txt"
    if path.exists() or not row.txt_url:
        return
    try:
        r = requests.get(row.txt_url, timeout=60)
        if r.ok:
            path.write_bytes(r.content)
    except requests.RequestException:
        pass  # missing files are reported later as "not downloaded"


def list_projects():
    """World Bank project records for the three countries."""
    rows = []
    for code in COUNTRIES:
        offset = 0
        while True:
            d = get_json(f"{API}/projects", {
                "format": "json", "countrycode_exact": code, "rows": 500, "os": offset,
                "fl": "id,project_name,status,boardapprovaldate,closingdate,"
                      "totalcommamt,lendinginstr,sector1,project_abstract",
            })
            projs = list(d["projects"].values())
            for p in projs:
                abstract = p.get("project_abstract") or {}
                if isinstance(abstract, dict):
                    abstract = abstract.get("cdata", "")
                rows.append({
                    "project_id": p.get("id"), "country": COUNTRIES[code],
                    "project_name": p.get("project_name"), "status": p.get("status"),
                    "approval_date": (p.get("boardapprovaldate") or "")[:10],
                    "closing_date": (p.get("closingdate") or "")[:10],
                    "commitment_usd_m": pd.to_numeric(
                        str(p.get("totalcommamt", "")).replace(",", ""), errors="coerce") / 1e6,
                    "instrument": p.get("lendinginstr"),
                    "sector": (p.get("sector1") or {}).get("Name") if isinstance(p.get("sector1"), dict) else None,
                    "description": " ".join(str(abstract).split()),
                })
            offset += len(projs)
            if not projs or offset >= int(d["total"]):
                break
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 2. Parse one ISR text into a report row + a list of facts
# ----------------------------------------------------------------------------
RATING_SCALE = {  # higher = better
    "Highly Satisfactory": 6, "Satisfactory": 5, "Moderately Satisfactory": 4,
    "Moderately Unsatisfactory": 3, "Unsatisfactory": 2, "Highly Unsatisfactory": 1,
}
RISK_SCALE = {"Low": 1, "Moderate": 2, "Substantial": 3, "High": 4}  # higher = riskier

_RATING = "|".join(sorted(RATING_SCALE, key=len, reverse=True))
_RISK = "|".join(RISK_SCALE)
DATE = r"\d{2}-[A-Z][a-z]{2}-\d{4}"
NUM = r"-?[\d,]+(?:\.\d+)?"
LOAN = r"(?:[A-Z]{2,5}-[A-Z0-9]{3,8})"

# page headers/footers repeated on every page; removed from free text
NOISE = re.compile(
    r"^\s*(Public Disclosure Copy|The World Bank\s+Implementation Status.*|.*Page \d+ of \d+)\s*$"
)


def to_date(s):
    return pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")


def to_num(s):
    return pd.to_numeric(str(s).replace(",", ""), errors="coerce")


def parse_ratings(text):
    """Previous / current ratings for progress to objective (PDO), implementation (IP), risk."""
    out = {}
    rows = {
        "pdo": (r"Progress towards achievement of PDO", _RATING),
        "ip": (r"Overall Implementation Progress \(IP\)", _RATING),
        "risk": (r"Overall Risk Rating", _RISK),
    }
    for key, (label, values) in rows.items():
        m = re.search(rf"{label}\s+({values}|--)?\s{{2,}}({values})\b", text)
        if m:
            out[f"{key}_prev"] = m.group(1) if m.group(1) not in (None, "--") else None
            out[f"{key}_curr"] = m.group(2)
    return out


def parse_disbursements(text):
    """Rows of the 'Disbursements (by loan)' table."""
    pattern = re.compile(
        rf"^\s*(?:P\d{{6}}\s+)?({LOAN})\s+(Effective|Closed|Not Effective|Signed|Approved|\w+)\s+"
        rf"(?:([A-Z]{{3}})\s+)?({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s*%?",
        re.M,
    )
    rows = []
    for m in pattern.finditer(text):
        loan, status, cur, orig, rev, canc, disb, undisb, pct = m.groups()
        rows.append({
            "loan": loan, "status": status, "currency": cur or "USD",
            "original": to_num(orig), "revised": to_num(rev), "cancelled": to_num(canc),
            "disbursed": to_num(disb), "undisbursed": to_num(undisb), "pct_disbursed": to_num(pct),
        })
    return rows


def parse_key_dates(text):
    """Rows of the 'Key Dates (by loan)' table, plus the project-level key dates."""
    pattern = re.compile(
        rf"^\s*(?:P\d{{6}}\s+)?({LOAN})\s+[A-Za-z ]+?\s+({DATE})\s+({DATE})?\s*({DATE})?\s+({DATE})\s+({DATE})\s*$",
        re.M,
    )
    loans = [dict(zip(["loan", "approval", "signing", "effectiveness", "orig_closing", "rev_closing"], m.groups()))
             for m in pattern.finditer(text)]
    project = {}
    for key, label in [("approval_date", "Bank Approval Date"), ("effectiveness_date", "Effectiveness Date"),
                       ("orig_closing", "Original Closing Date"), ("rev_closing", "Revised Closing Date")]:
        m = re.search(rf"{label}:\s*({DATE})", text)
        if m:
            project[key] = m.group(1)
    return loans, project


def parse_indicators(text):
    """Result indicators: name, unit, baseline / previous / current / target values."""
    rows, name, unit = [], None, None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^\s*(.{5,}?)\s*\(([^,()]+(?:\([^)]*\))?),\s*(?:Custom|Corporate)[^)]*\)\s*$", line)
        if m:
            name, unit = m.group(1).strip(), m.group(2).strip()
            continue
        if name and re.match(r"^\s*Value\s{2,}", line):
            values = re.split(r"\s{2,}", line.strip())[1:]
            if len(values) == 4:
                dates = []
                nxt = lines[i + 2] if i + 2 < len(lines) else ""
                if re.match(r"^\s*Date\s{2,}", lines[i + 1] if i + 1 < len(lines) else ""):
                    nxt = lines[i + 1]
                if nxt.strip().startswith("Date"):
                    dates = re.split(r"\s{2,}", nxt.strip())[1:]
                rows.append({"indicator": name, "unit": unit,
                             **dict(zip(["baseline", "previous", "current", "target"], values)),
                             "current_date": dates[2] if len(dates) == 4 else None,
                             "target_date": dates[3] if len(dates) == 4 else None})
            name = None
    return rows


def parse_action_plan(text):
    """Program Action Plan rows (only in Program-for-Results reports): action, responsibility, status."""
    rows = []
    lines = text.splitlines()
    for i, header in enumerate(lines):
        if not re.match(r"^\s*Source\s+DLI#\s+Responsibility", header):
            continue
        # cells can be empty, so each value is matched to the header column it sits under
        columns = {m.group(): m.start() for m in
                   re.finditer(r"Source|DLI#|Responsibility|Timing Value|Timing|Status", header)}
        # the values line, plus up to 2 following lines where long values wrap
        # (page headers/footers are skipped: a table row can sit after a page break)
        below = [l for l in lines[i + 1:i + 14]
                 if l.strip() and not NOISE.match(l) and "Implementation Status" not in l
                 and not re.match(r"^\s*.+\(P\d{6}\)\s*$", l)]
        record = {}
        for row in below[:3]:
            if re.match(r"^\s*(Completion|Measurement|Comments|Action Description)", row):
                break
            for cell in re.finditer(r"\S+(?: \S+)*", row):
                col = min(columns, key=lambda c: abs(columns[c] - cell.start()))
                record[col] = (record.get(col, "") + " " + cell.group()).strip()

        # the action text sits around the "Action Description" label just above the table
        label = next((j for j in range(i - 1, max(0, i - 8), -1) if "Action Description" in lines[j]), None)
        desc = []
        if label is not None:
            for j in range(label - 1, i):
                line = lines[j]
                if j == label - 1 and not re.match(r"^\s{15,}\S", line):
                    continue  # line above the label belongs to the description only if indented
                desc.append(line.replace("Action Description", "").strip())
        rows.append({"action": " ".join(d for d in desc if d)[:300] or "(no description)",
                     "responsibility": record.get("Responsibility"),
                     "due": record.get("Timing Value"), "status": record.get("Status")})
    return rows


def section(text, start, ends, max_chars=4000):
    """Free text between a heading and the next heading, without page headers/footers."""
    m = re.search(start, text)
    if not m:
        return None
    rest = text[m.end():]
    stop = min([e.start() for e in (re.search(p, rest) for p in ends) if e] + [len(rest)])
    lines = [l.strip() for l in rest[:stop].splitlines()
             if l.strip() and not NOISE.match(l) and not re.match(r"^.+\(P\d{6}\)$", l.strip())]
    return " ".join(lines)[:max_chars] or None


def clean_text(text):
    """Remove private-use symbol glyphs (PDF bullets/ticks) and non-breaking spaces."""
    symbols = "[" + chr(0xE000) + "-" + chr(0xF8FF) + chr(0x25BA) + "]"  # U+E000..U+F8FF and the arrow
    text = re.sub(symbols, " ", text)
    return text.replace(chr(0xA0), " ")


def parse_isr(text):
    """Return (report dict, facts list) for one ISR text."""
    text = clean_text(text)
    rep = {}
    m = re.search(r"Seq No:\s*(\d+)", text)
    rep["seq_no"] = int(m.group(1)) if m else None
    m = re.search(rf"Archived on\s*({DATE})", text, re.I)
    rep["archived_date"] = m.group(1) if m else None
    m = re.search(r"\|\s*(Investment Project Financing|Program-for-Results Financing|Specific Investment Loan|"
                  r"Development Policy Lending|[A-Z][A-Za-z\- ]+(?:Financing|Loan|Lending))\s*\|", text)
    rep["instrument"] = m.group(1) if m else None
    m = re.search(r"Implementing Agencies:\s*(.+)", text)
    rep["implementing_agency"] = m.group(1).strip() if m else None
    rep.update(parse_ratings(text))

    disb = parse_disbursements(text)
    loans, dates = parse_key_dates(text)
    rep.update(dates)
    if loans and "rev_closing" not in rep:  # newer format has dates only per loan
        rep["approval_date"] = min(loans, key=lambda l: to_date(l["approval"]))["approval"]
        rep["effectiveness_date"] = loans[0]["effectiveness"]
        rep["orig_closing"] = max((l["orig_closing"] for l in loans), key=to_date)
        rep["rev_closing"] = max((l["rev_closing"] for l in loans), key=to_date)
    if disb:
        currencies = {d["currency"] for d in disb}
        rep["currency"] = currencies.pop() if len(currencies) == 1 else "MIXED"
        rep["financing_m"] = round(sum(d["revised"] for d in disb), 2)
        rep["disbursed_m"] = round(sum(d["disbursed"] for d in disb), 2)
        if rep["currency"] != "MIXED" and rep["financing_m"] > 0:
            rep["pct_disbursed"] = round(100 * rep["disbursed_m"] / rep["financing_m"], 2)
        else:
            rep["financing_m"] = rep["disbursed_m"] = None

    rep["key_issues"] = section(
        text, r"Implementation Status and Key Decisions",
        [r"\n\s*(Risks|MPA Program|Data on Financial Performance|\d\.\s+[A-Z ]{6,}|Results|"
         r"Systematic Operations|Risk Category|Disbursements)\b"])

    facts = []
    for k in ("pdo", "ip", "risk"):
        for when in ("prev", "curr"):
            if rep.get(f"{k}_{when}"):
                facts.append(("rating", k.upper(), when, rep[f"{k}_{when}"], None))
    for d in disb:
        for f in ("original", "revised", "cancelled", "disbursed", "undisbursed", "pct_disbursed"):
            facts.append(("disbursement", d["loan"], f, d[f], "%" if f == "pct_disbursed" else d["currency"] + " m"))
    for l in loans:
        for f in ("approval", "effectiveness", "orig_closing", "rev_closing"):
            if l.get(f):
                facts.append(("key_date", l["loan"], f, str(to_date(l[f]).date()), "date"))
    for ind in parse_indicators(text):
        for f in ("baseline", "previous", "current", "target"):
            facts.append(("indicator", ind["indicator"], f, ind[f], ind["unit"]))
        if ind["target_date"]:
            facts.append(("indicator", ind["indicator"], "target_date",
                          str(to_date(ind["target_date"]).date()), "date"))
    for a in parse_action_plan(text):
        for f in ("responsibility", "due", "status"):
            if a[f]:
                facts.append(("action_plan", a["action"], f, a[f], None))
    return rep, facts


# ----------------------------------------------------------------------------
# 3. Clean, add the risk target and the train/val/test split, save
# ----------------------------------------------------------------------------
def build_reports(meta):
    """Parse every cached ISR; return (reports, facts, log of failures)."""
    reports, facts, failed = [], [], []
    for row in meta.itertuples():
        path = CACHE / "isr_txt" / f"{row.doc_id}.txt"
        if not path.exists():
            failed.append((row.doc_id, "not downloaded"))
            continue
        rep, doc_facts = parse_isr(path.read_text(encoding="utf-8", errors="replace"))
        if not rep.get("ip_curr"):
            failed.append((row.doc_id, "no ratings table"))
            continue
        record = {**row._asdict(), **rep}
        if not isinstance(row.project_id, str):  # a few listings miss the project id
            m = re.search(r"\((P\d{6})\)", path.read_text(encoding="utf-8", errors="replace"))
            record["project_id"] = m.group(1) if m else None
        if not record["project_id"]:
            failed.append((row.doc_id, "no project id"))
            continue
        reports.append(record)
        facts += [(row.doc_id, record["project_id"], *f) for f in doc_facts]
    reports = pd.DataFrame(reports).drop(columns=["Index", "txt_url"])
    facts = pd.DataFrame(facts, columns=["doc_id", "project_id", "section", "item", "field", "value", "unit"])
    return reports, facts, pd.DataFrame(failed, columns=["doc_id", "reason"])


def clean_reports(rep):
    # one row per report: the same ISR is sometimes published twice
    # (same project + same report number, or same project + same sequence number)
    rep["n_filled"] = rep.notna().sum(axis=1)
    rep = rep.sort_values("n_filled", ascending=False)
    rep["report_key"] = rep["report_no"].fillna(rep["doc_id"].astype(str))
    rep = rep.drop_duplicates(["project_id", "report_key"])
    has_seq = rep["seq_no"].notna()
    rep = pd.concat([rep[has_seq].drop_duplicates(["project_id", "seq_no"]), rep[~has_seq]])
    rep = rep.drop(columns=["n_filled", "report_key"])

    for col in ["archived_date", "approval_date", "effectiveness_date", "orig_closing", "rev_closing"]:
        rep[col] = to_date(rep[col])
    rep["report_date"] = rep["archived_date"].fillna(pd.to_datetime(rep["report_date"]))
    rep = rep.drop(columns="archived_date")

    # ratings as numbers (PDO / IP: 1-6 higher is better; risk: 1-4 higher is riskier)
    for k in ("pdo", "ip"):
        for w in ("prev", "curr"):
            rep[f"{k}_{w}_score"] = rep[f"{k}_{w}"].map(RATING_SCALE)
    for w in ("prev", "curr"):
        rep[f"risk_{w}_score"] = rep[f"risk_{w}"].map(RISK_SCALE)

    # schedule features
    rep["closing_extended_days"] = (rep["rev_closing"] - rep["orig_closing"]).dt.days
    span = (rep["rev_closing"] - rep["effectiveness_date"]).dt.days
    rep["time_elapsed_pct"] = (100 * (rep["report_date"] - rep["effectiveness_date"]).dt.days / span).round(1)
    rep.loc[span <= 0, "time_elapsed_pct"] = None

    # risk target: does the PDO or IP rating drop in the project's NEXT report?
    rep = rep.sort_values(["project_id", "report_date"])
    nxt = rep.groupby("project_id")[["pdo_curr_score", "ip_curr_score", "doc_id"]].shift(-1)
    rep["next_doc_id"] = nxt["doc_id"]
    drop = (nxt["pdo_curr_score"] < rep["pdo_curr_score"]) | (nxt["ip_curr_score"] < rep["ip_curr_score"])
    rep["rating_dropped_next"] = drop.astype("Int64").where(nxt["doc_id"].notna())

    # split by project so that no project appears in two splits (no leakage)
    projects = sorted(rep["project_id"].unique())
    order = pd.Series(projects).sample(frac=1, random_state=42).tolist()
    n = len(order)
    split = {p: "train" if i < 0.7 * n else "val" if i < 0.85 * n else "test" for i, p in enumerate(order)}
    rep["split"] = rep["project_id"].map(split)

    cols = ["doc_id", "project_id", "country", "title", "report_no", "seq_no", "report_date", "instrument",
            "implementing_agency", "pdo_prev", "pdo_curr", "ip_prev", "ip_curr", "risk_prev", "risk_curr",
            "pdo_prev_score", "pdo_curr_score", "ip_prev_score", "ip_curr_score", "risk_prev_score",
            "risk_curr_score", "approval_date", "effectiveness_date", "orig_closing", "rev_closing",
            "closing_extended_days", "time_elapsed_pct", "currency", "financing_m", "disbursed_m",
            "pct_disbursed", "key_issues", "next_doc_id", "rating_dropped_next", "split", "pdf_url"]
    return rep[cols].reset_index(drop=True)


def main():
    CACHE.mkdir(exist_ok=True)
    (CACHE / "isr_txt").mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)

    print("1/4 listing reports and projects ...")
    meta = list_isrs()
    projects = list_projects().drop_duplicates("project_id")

    print(f"2/4 downloading {len(meta)} report texts (cached) ...")
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(download_text, meta.itertuples()))

    print("3/4 parsing ...")
    reports, facts, failed = build_reports(meta)
    reports = clean_reports(reports)
    facts = facts[facts["doc_id"].isin(reports["doc_id"])]
    projects = projects[projects["project_id"].isin(reports["project_id"]) | (projects["country"] == "Jordan")]

    print("4/4 saving ...")
    projects.to_csv(DATA / "projects.csv", index=False)
    reports.to_csv(DATA / "reports.csv", index=False)
    facts.to_csv(DATA / "facts.csv", index=False)
    failed.to_csv(CACHE / "parse_failures.csv", index=False)

    print(f"\nreports listed: {len(meta)} | parsed: {len(meta) - len(failed)} | "
          f"after removing duplicates: {len(reports)} | failed: {len(failed)}")
    print(failed["reason"].value_counts().to_string())
    print(f"projects: {reports['project_id'].nunique()} | facts: {len(facts)}")


if __name__ == "__main__":
    main()
