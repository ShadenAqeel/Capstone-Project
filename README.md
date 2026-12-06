# Member 1 data: read this first

Real World Bank data on project status reports (ISRs) for **Jordan, Egypt and Morocco**, plus a small generated part for the demo and the final test.

```
member1_data/
├── README.md            this file
├── build_data.py        downloads, parses and cleans the real data  -> projects.csv, reports.csv, facts.csv
├── generate_demo.py     builds the generated part                    -> demo_portfolio.csv, arabic_reports/, test_claims.csv, page_images/
├── eda.ipynb            EDA (already run: open it to see the charts and notes)
├── intake.py            FEATURE 1: read_document(file) -> pages [{page, text, method: text|ocr, regions}]
├── train_intake.py      trains the ResNet18 region classifier and evaluates OCR
├── models/              region_resnet18.pt (fine-tuned weights)
├── results/             classifier_eval.json, ocr_eval.csv
├── report_sections_8_13.md      report sections 8 (Data) and 13 (Challenges), English, ready to paste
├── report_sections_8_13_AR.md   the same sections in Arabic
└── data/
    ├── projects.csv         267 rows   World Bank project records
    ├── reports.csv        1,337 rows   one row per status report: main training table
    ├── facts.csv         95,870 rows   every value from the report tables, one fact per row
    ├── demo_portfolio.csv    32 rows   4 real Jordanian projects with tasks, dependencies, RACI
    ├── test_claims.csv       50 rows   labelled claims: TEST ONLY, never train on them
    ├── arabic_reports/       10 files  short Arabic status reports with deliberate errors
    └── page_images/          32 PNGs   real report pages as images + index.csv
```

**Re-run:** `python build_data.py` (about 5 min the first time, about 1 min after that, since downloads are cached in `.cache/`), then `python generate_demo.py`.
Install everything with `pip install -r requirements.txt`. The `.cache/` folder (not in git) can be deleted at any time.

---

## Who uses what

| File | Member 2 (NLP) | Member 3 (risk, conflicts, what-if) | Member 4 (app, summary) |
|---|---|---|---|
| `reports.csv` | `key_issues` text for claim extraction | **training table** for ④ | dashboard figures |
| `facts.csv` | **evidence** for ③; build claim pairs from it | — | `action_plan` → owner for ⑦ |
| `projects.csv` | — | `description` for scope similarity ⑤ | project names |
| `demo_portfolio.csv` | — | **dependency graph** for ⑤ and ⑥ | RACI for ⑦ |
| `arabic_reports/` + `test_claims.csv` | **final test** of ② and ③ | — | demo uploads |
| `page_images/` | — | — | test images for ① |
| `intake.py` | `read_document` output feeds `extract_claims` | — | called first when a file is uploaded |

---

## Files and columns

### `reports.csv`: one row per status report
| Column | Meaning |
|---|---|
| `doc_id`, `project_id`, `country`, `title`, `report_no`, `seq_no`, `report_date` | identity of the report |
| `instrument`, `implementing_agency` | descriptive |
| `pdo_prev/curr`, `ip_prev/curr`, `risk_prev/curr` | ratings as text: progress toward the objective (PDO), implementation progress (IP), overall risk |
| `*_score` | the same ratings as numbers: PDO/IP 1–6 (**higher = better**), risk 1–4 (**higher = riskier**) |
| `approval_date`, `effectiveness_date`, `orig_closing`, `rev_closing` | key dates (ISO format) |
| `closing_extended_days` | revised minus original closing date (>0 means an approved extension) |
| `time_elapsed_pct` | % of the project's time used at the report date |
| `currency`, `financing_m`, `disbursed_m`, `pct_disbursed` | money, in millions of the loan currency (all USD except one report) |
| `key_issues` | the "Implementation Status and Key Decisions" text |
| `next_doc_id`, **`rating_dropped_next`** | **risk target**: 1 if the PDO or IP rating is lower in the project's next report; empty for each project's last report |
| `split` | `train` / `val` / `test`, **by project** (70/15/15), so no project is in two splits. Use it. |
| `pdf_url` | link to the original PDF |

### `facts.csv`: one value per row (evidence)
`doc_id, project_id, section, item, field, value, unit`

| `section` | `item` | `field` examples |
|---|---|---|
| `rating` | PDO / IP / RISK | prev, curr |
| `disbursement` | loan number (e.g. IBRD-94450) | original, revised, cancelled, disbursed, undisbursed, pct_disbursed |
| `key_date` | loan number | approval, effectiveness, orig_closing, rev_closing |
| `indicator` | indicator name | baseline, previous, current, target, target_date |
| `action_plan` | action description | **responsibility**, due, status |

How to turn this into claim pairs (Member 2): copy a value → *consistent*; change it → *contradicting*; ask about something not in the table → *not enough evidence*.

### `demo_portfolio.csv`: 4 real Jordanian projects with invented tasks
Projects: ARDI (P167946), Water Sector Efficiency (P176619), Digital Government (P180291), Youth Technology and Jobs (P170669). Project start dates are the real effectiveness dates.
Columns: `task_id, task_name, task_name_ar, duration_days, predecessors` (`;`-separated, may point to another project), `planned_start, planned_finish` (forward pass), `status, pct_complete` (as planned at `status_date` = 2025-03-31), `responsible, accountable, consulted, informed`.

**Built-in situations for Member 3 to find:**
- **Cross-project dependency:** A3 (ARDI) waits for W3 (Water); Y4 (Youth) waits for G3 (Digital Government).
- **Schedule beyond the closing date:** because of Y4 → G3, Youth's last task Y8 finishes 2027-06-06, after the project's revised closing date of 2027-02-28.
- **Overlapping scope:** A2 vs W3/W7 (water planning); G4 vs Y4 (digitizing government services).

### `test_claims.csv` + `arabic_reports/`: the final test set
10 reports (r01–r10), 5 claims each = **50 claims: 20 consistent, 20 contradicting, 10 not enough evidence**.
Columns: `claim_id, report_file, project_id, claim_text_ar, claim_type, claimed_value, label, true_value, evidence_file, evidence_ref, error_type, checked_by`.
Error types: inflated amount or percentage, wrong date, **outdated closing date replaced by an approved extension** (r09), overstated rating, premature completion, wrong owner, wrong target, wrong task status or finish date.

### `page_images/`: input for computer vision (feature ①)
8 real ISR PDFs × first 4 pages, each saved as one of `clean`, `blurred`, `rotated`, `low_res` (8 each).
`index.csv` holds free labels from the PDF's text layer: `true_text` (to score OCR) and `table_bboxes_px` (table positions in pixels at 150 dpi; valid when `bboxes_match_image` is true, i.e. not for rotated pages).

---

## Preprocessing done (for report section 8)
1. Downloaded all 1,407 ISRs listed for the three countries (2010–2025) as text.
2. Removed page headers and footers and PDF symbol glyphs.
3. Parsed both report layouts (2010–2024 and the newer 2024–2025 one).
4. Dropped 43 reports with no ratings table and 27 duplicate publications, leaving **1,337 reports, 192 projects**.
5. Ratings mapped to numbers; dates converted to ISO format; amounts converted to numbers.
6. Added features (`closing_extended_days`, `time_elapsed_pct`, `pct_disbursed`), the target and the project-level split.
7. Checked against a report read by hand: ARDI sequence 4 gives 56.59 of 125.00 = 45.27% disbursed and "Responsibility: MoA", both matching the PDF (asserted in `eda.ipynb`).

## Known limitations (for report section 13)
- **Class imbalance:** only 16.9% of reports are followed by a rating drop. Use AUC/F1 and `class_weight="balanced"`.
- **Missing risk ratings:** about 30–40% of reports (older ones had no overall risk rating).
- **Indicators:** parsed for 869 of 1,337 reports. The newer 2024–2025 layout's indicator tables are not parsed.
- **Action plans** exist only in Program-for-Results projects (177 reports). "Client" means the government side in general.
- **Demo tasks are invented:** task names, durations and dependencies are made up, so task statuses come from the plan, not from real progress.
- **Test labels were constructed, not judged:** each claim was built from a known record, so the label is correct by construction. A teammate should still read through all 50 and fill in `checked_by` before the final test.

---

## Feature ①: document intake (`intake.py`)
```python
from intake import read_document
pages = read_document("report.pdf")   # .pdf, .png, .jpg or .txt
```
For each page:
1. **Readability check:** usable text layer → `method="text"`. No text or garbled text → the page is rendered and read with OCR (`method="ocr"`).
2. **OCR:** EasyOCR, English first, then Arabic + English if confidence is low.
3. **Regions (OCR pages):** OCR lines are grouped into blocks, and each block is labelled `table` or `text` by a **ResNet18 pretrained on ImageNet and fine-tuned on our report crops** (transfer learning).

Re-train or re-evaluate: `python train_intake.py download` (100 training PDFs), then `python train_intake.py classifier` (about 10 min on CPU); `python train_intake.py ocr 8` (about 2 min per page on CPU).
EasyOCR and ResNet weights download automatically the first time.

### Results

**Region classifier (table vs. text):** 2,026 training crops from 100 PDFs of train-split projects; tested on 167 crops (76 table, 91 text) from 8 held-out documents of other projects.

| Model | Accuracy (clean) | Macro-F1 (clean) | Accuracy (blurred / low-res) |
|---|---|---|---|
| ResNet18 fine-tuned (transfer learning) | **99.4%** | **0.994** | **100.0%** |
| Baseline: logistic regression on 32×32 pixels | 95.2% | 0.951 | 95.2% |
| Always predict the majority class | 54.5% | — | — |

The damaged test crops really differ from the clean ones; the model gives the same answers on them because it was trained with the same kind of damage. The test set is small (167 crops from 8 documents), so treat differences of a point or two as noise.

**OCR: numbers recovered from an image page** (the plan's metric: same figures from the text page and its image copy). Scored on 32 page images from 8 documents (Jordan, Egypt, Morocco).

| Variant | Pages | Numbers on the pages | Found by OCR | Text layer only (baseline) |
|---|---|---|---|---|
| clean | 8 | 170 | 93% | 0% |
| rotated | 8 | 179 | 94% | 0% |
| blurred | 8 | 218 | 50% | 0% |
| low_res | 8 | 272 | 35% | 0% |
| **All** | 32 | 839 | **63%** | 0% |

**Readability check:** all 145 pages of the 8 real PDFs were correctly marked as text pages; empty pages are marked `image` and pages with `(cid:..)` or broken encoding are marked `garbled`.
