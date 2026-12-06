# Report sections, Member 2: claim extraction and verification

For the team report. Every number is copied from the file in `nlp/results/` named beside it or at the head of its
table. Longer tables are in `nlp/RESULTS.md`; the errors claim by claim are in `nlp/ERROR_ANALYSIS.md`.

---

## 7. Methodology

### 7.1 Data and the held-out rule

Member 2 uses three of Member 1's files: `reports.csv` (one row per project status report, with ratings, closing
dates, financing and disbursement), `facts.csv` (indicator, action-plan, disbursement, key-date and rating facts
taken from the reports) and `demo_portfolio.csv` (the task table of the four demo projects). The final test is 10
Arabic status reports with 50 labeled claims, 20 consistent, 20 contradicting and 10 with no evidence
(`test_final-hybrid_20261206-104431.json`, support per label); its claims are about the four projects of
`demo_portfolio.csv` (the project IDs in `nlp/outputs/final_outputs.json`).

Most of those four projects sit in the `train` part of Member 1's split. So the split column alone does not keep the
test out of training. The rule applied throughout is stronger: nothing about a project of `demo_portfolio.csv` is
used to build a training or development example. Code takes projects only from `nlp.data.projects_in("train")` and
`projects_in("val")`, which leave those projects out, and a unit test checks it. The test files themselves
(`data/test_claims.csv`, `data/arabic_reports/` and the generator that builds them) were not read during
development. The scoring command and the export of the final outputs read them, and both refuse to run except on a
clean tree at a tag `m2-final-*`; the only other reader is a unit test that reads the project-ID column of the test
file, to check that every test project is held out (`nlp/tests/test_data_rules.py`).

Development used the val projects: 28 projects with 162 reports (`step1_val_inventory.json`). Training pairs for the
NLI model used the train projects, 132 of them (`step4_pairs_summary.json`).

### 7.2 The two tasks

**Extraction**, `extract_claims(text)`: from an Arabic report, return each checkable sentence as
`{claim, project, type, value, date}`. The sentence is copied exactly; `type` is one of the eleven types of the test
file (`disbursed`, `pct`, `closing`, `closing_original`, `rating`, `action_status`, `action_owner`, `indicator`,
`task_finish`, `task_status`, `none`); `value` is a number, an ISO date or a text value in the form the records use.
A field the text does not state is `None`; nothing is guessed. Scored by detection precision and recall over the
labeled sentences and by accuracy of type and value (a value counts only when the type is right).

**Verification**, `verify(claim)`: return `{label, evidence, reason}`, with label `consistent`, `contradicting` or
`not_enough_evidence`, the record used (file, row, value) and one sentence for a PMO reader. Missing evidence is
never `contradicting`. Scored by accuracy, macro-F1 and recall of `contradicting` (the costly miss for a PMO), per
label and per claim type, in two modes: on the labeled claims (verification alone) and end to end (the extractor's
claims, matched to the labeled sentences, then verified).

### 7.3 Methods and baselines

| Task | Baseline | Delivered method | Also scored |
|---|---|---|---|
| Extraction | regex-v2 | llm-v1 | |
| Verification | rules-tfidf | hybrid | nli-zero-shot, nli-finetuned |

- **regex-v2 (baseline extractor).** Keyword rules per claim type (`nlp/config/extraction_rules.yaml`) and parsers for
  Arabic and English amounts, percentages and dates. A sentence that matches no rule is typed `none`.
- **llm-v1 (delivered extractor).** Claude Haiku (`claude-haiku-5-5`, `settings.yaml`) is given a fixed JSON format
  and two development reports other than the one being processed as examples. It returns each sentence exactly as
  written, its type, and the words that state the value; our code parses the value from those words, so the model
  never produces a number or date. Current Claude models take no temperature setting; reproducibility comes from a
  disk cache of every response.
- **rules-tfidf (baseline verifier).** The claim's project and type select the table and field, from the project's
  latest report (an open assumption with the team). Among several rows (indicators, action items, tasks) TF-IDF
  similarity picks one, above a floor. A number is consistent when the record, rounded to the precision the claim is
  written at, equals it (45 against 45.27); dates must be equal; ratings and statuses are compared after mapping the
  Arabic wording to the record's English value through `nlp/config/terms.yaml`. No matching record, or a `none` claim:
  `not_enough_evidence`.
- **nli-zero-shot.** A published multilingual NLI checkpoint (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`,
  MIT licence per `settings.yaml`, pinned revision in `step4_train_report.json`) used as it is: the claim sentence is paired with every
  candidate record written as a sentence; the record with the highest 1 - P(neutral) is the one the claim is about if
  it reaches a threshold tau, and the model's entailment or contradiction gives the label.
- **nli-finetuned.** The same checkpoint fine-tuned for 3 epochs on claim–record pairs from train projects only:
  4,078 pairs (1,179 consistent, 1,186 contradicting, 1,713 not enough evidence) built from 2,400 claims in Arabic and
  English templates, 1,143 sentences reworded by Claude Haiku and kept only when their value read back (by a second
  model for ratings, statuses and owners, by our parsers for numbers and dates); 3,544 pairs to fit and 534
  pairs of 20 held-out train projects to check (`step4_pairs_summary.json`). On the check pairs the saved seed reaches
  accuracy 0.9775 and macro-F1 0.9757 (`step4_train_report.json`). These pairs are not development data and say
  little about the test.
- **hybrid (delivered verifier).** The fine-tuned model decides which record a claim is about; the rules compare the
  value. Claims with one candidate record (disbursed, pct, closing, closing_original) go to the rules directly.
  A status claim is paired with the status records of both the task table and the action plan, because a sentence
  alone often cannot say which table an activity belongs to. When a claim's own kind has no record above tau, the
  project's other item records are tried and the best one decides what is compared, with the value read again from
  the sentence; an owner is then accepted only when the sentence names it. tau = 0.5 was chosen on part A of
  dev_hard; every value from 0.3 to 0.9 gave the same scores there (`step4_threshold_hybrid.json`). That grid was
  measured on the step 4 hybrid, before the two-table search for status claims and the fallback to other item
  records were added; the threshold was not chosen again for the delivered version.

The baselines were not tuned to close a gap, and the delivered methods were not tuned until they won.

### 7.4 Development sets and what each can tell

| Set | Claims | Written by | What it can tell |
|---|---|---|---|
| dev | 100 in 20 reports, 19 val projects (`step1_dev_set_summary.json`) | our templates, 2:2:1 label mix like the test, all eleven types, an invented task table | whether the code runs and parses the forms it was built for. Its labels follow the rules the verifiers implement, so it cannot separate the verifiers |
| dev_hard | 108 kept of 110: part A 55, part B 53 (`step3b_dev_hard_summary.json`) | dev claims rewritten by Claude Sonnet, each value read back by Claude Opus; 10 added claims about items no record holds | robustness to rewording. Part A chose the thresholds; part B is reported apart. Rewritten the same way as the training pairs, so it favours the fine-tuned model |
| dev_probe | 32 (`freeze_dev_tables.json`) | by hand, outside this repository's builders | free wording. Seen: its errors shaped later rounds |
| dev_probe2 | 42 | by hand | free wording. Seen after its first scoring |
| dev_probe3 | 29 | by hand | free wording. Unseen when first scored; the cleanest development check |

For the seen probes only the first scoring compares methods fairly, since the hybrid was changed after their errors
were read and the baselines were not. `nlp/RESULTS.md` gives both numbers.

### 7.5 Freeze and the one-run rule

The delivered and baseline methods were declared in `nlp/config/settings.yaml` (`final:`), the development tables
were regenerated from a clean tree, and the code was tagged `m2-final-1` (commit d4246af). One script,
`nlp/scripts/final_test.sh`, then ran each method once: both extractors, the four verifiers on labeled claims, the
delivered system and the baseline pipeline end to end, and an export of the delivered system's outputs over the test
reports. It writes each run to `nlp/results/TEST_RUNS.md` as started before it begins and refuses a method already
listed; the scorer refuses a dirty tree or a commit without the tag. The record shows nine runs, all with
`"dirty": false` (`TEST_RUNS.md`, the nine `test_final-*.json` files). Eight ran at d4246af through `final_test.sh`,
each with its "started" line written before the run. The ninth, regex-v2 + hybrid end to end, was started directly with
the scorer on tag `m2-final-2` (commit 518fcdb), so it has no "started" line: that it ran once rests on its single
result line and single result file. It was added after the freeze at Member 4's request, because it is the pipeline
the site uses without an API key. The pairing was added after the first test, when that test's errors had already been listed (`test_error_listing.json`); nothing was tuned for it. The method files are identical between `m2-final-1` and `m2-final-2`;
between the tags only write-up scripts were added. The wrong verdicts were listed with their test sentences only after the test, for
the error analysis (`test_error_listing.json`).

---

## 9-A. Results and error analysis (extraction and verification)

### 9-A.1 Test results

Extraction (`test_final-llm-v1_20261206-104357.json`, `test_final-regex-v2_20261206-104314.json`)

| Extractor | Precision | Recall | Type | Value | All fields |
|---|---|---|---|---|---|
| llm-v1 (delivered) | 1.0 | 1.0 (50/50) | 46/50 (0.92) | 44/50 (0.88) | 0.88 |
| regex-v2 (baseline) | 1.0 | 1.0 (50/50) | 40/50 (0.8) | 40/50 (0.8) | 0.8 |

Verification on labeled claims (`test_final-rules-tfidf_20261206-104359.json`, `test_final-nli-zero-shot_20261206-104411.json`,
`test_final-nli-finetuned_20261206-104419.json`, `test_final-hybrid_20261206-104431.json`)

| Verifier | Correct | Accuracy | Macro-F1 | Recall contradicting |
|---|---|---|---|---|
| rules-tfidf (baseline) | 40/50 | 0.8 | 0.7927 | 0.7 (14/20) |
| nli-zero-shot | 35/50 | 0.7 | 0.7076 | 0.75 (15/20) |
| nli-finetuned | 47/50 | 0.94 | 0.9355 | 0.9 (18/20) |
| hybrid (delivered) | 47/50 | 0.94 | 0.9418 | 0.9 (18/20) |

End to end (`test_final-system-llm-hybrid_20261206-104433.json`, `test_final-system-regex-rules-tfidf_20261206-104433.json`,
`test_final-system-regex-hybrid_20261206-164604.json`)

| Pipeline | Correct | Accuracy | Macro-F1 | Recall contradicting | Gold consistent judged contradicting |
|---|---|---|---|---|---|
| llm-v1 + hybrid (delivered) | 47/50 | 0.94 | 0.9422 | 0.95 (19/20) | 2 |
| regex-v2 + rules-tfidf (baseline) | 34/50 | 0.68 | 0.6844 | 0.55 (11/20) | 0 |
| regex-v2 + hybrid (added after the freeze) | 47/50 | 0.94 | 0.9355 | 0.95 (19/20) | 1 |

Added after the freeze, at Member 4's request: the pipeline the site uses without an API key; run once on tag m2-final-2, whose method files are identical to m2-final-1.

Correct by claim type, end to end (same files)

| Pipeline | disbursed | pct | closing | closing_original | rating | indicator | action_status | action_owner | task_finish | task_status | none |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llm-v1 + hybrid | 5/5 | 5/5 | 6/6 | 1/1 | 7/7 | 2/2 | 4/5 | 0/2 | 4/4 | 3/3 | 10/10 |
| regex-v2 + rules-tfidf | 5/5 | 5/5 | 6/6 | 1/1 | 7/7 | 0/2 | 0/5 | 0/2 | 0/4 | 0/3 | 10/10 |
| regex-v2 + hybrid (added after the freeze) | 5/5 | 5/5 | 6/6 | 1/1 | 7/7 | 2/2 | 4/5 | 0/2 | 4/4 | 3/3 | 10/10 |

Development, end to end, for comparison (`freeze_dev_tables.json`; first sight from EXPERIMENTS.md, rows s4b, pa, u3)

| Set | llm-v1 + hybrid | when first scored | regex-v2 + rules-tfidf | regex-v2 + hybrid (added after the freeze) |
|---|---|---|---|---|
| dev_hard part B | 52/53 | | 31/53 | 45/53 |
| dev_probe (seen) | 29/32 | 25/32 | 16/32 | 23/32 |
| dev_probe2 (seen) | 40/42 | 33/42 | 17/42 | 33/42 |
| dev_probe3 (unseen) | 27/29 | 27/29 | 14/29 | 20/29 |

The last column comes from `pipeline_compare.json` (runs `fz-system-regex-hybrid` at commit 518fcdb, made before its
test run).

### 9-A.2 What the comparison shows

**The delivered system beats the baseline pipeline end to end: 47/50 against 34/50**, with recall of contradicting
19/20 against 11/20. On the report fields (disbursed, pct, closing, closing_original, rating) both are right on every
claim. The difference is the item claims: on action statuses, indicators and task claims the baseline pipeline is
right on 0 of 14 and the delivered system on 13 of 14. The baseline loses them in two ways: regex-v2 types 9 checkable
sentences `none`, and the rules find no record for 7 more, with no record found (`test_error_causes.json`); the item names
in the test sentences are Arabic and the record names English (`test_error_listing.json`). The same ordering held on every development set, unseen dev_probe3
included (27/29 against 14/29).

**Without an API key the site runs regex-v2 + hybrid (added after the freeze). It ties the delivered system on the
test, 47/50 each, and is clearly behind it on the hand-written probes.** The pairing was added after the first test, when that test's errors had already been listed (`test_error_listing.json`); nothing was tuned for it. On the test both pipelines are wrong on the same three claims (r02_c3, r06_c3, r06_c4), with recall of contradicting
19/20 each; on r02_c3 regex-v2's claim gets `not_enough_evidence` where the delivered system says contradicting, so the
regex pipeline gives 1 wrong contradicting verdict against 2. regex-v2 types 10 claims wrongly, and the hybrid still
gives 8 of them the gold verdict (`pipeline_compare.json`); 7 of the 8 were typed none and matched to the closest record (part 1c: r02_c4, r03_c4, r05_c4, r07_c3, r08_c2, r08_c4, r10_c4, whose verdict reasons in the result file begin "The claim was typed none; the closest record"); the eighth is r09_c2 (`test_final-system-regex-hybrid_20261206-164604.json`). On the three hand-written probes, end to end, it scores
0.6897 to 0.7857 (20/29 to 33/42) against 0.9062 to 0.9524 (29/32 to 40/42) for the delivered system, and recall of
contradicting on unseen dev_probe3 is 4/9 against 8/9. On dev_hard part B, rewritten by Claude Sonnet rather than by
hand, it is 45/53 against 52/53. The test's generated wording recurs across reports and suits regex patterns; the
probes' free wording does not. Our reading of the two sets of numbers is that the tie holds for template-like text
only.

**On labeled claims the hybrid is ahead of the rules baseline, 47/50 against 40/50.** The baseline's errors are
missed evidence, not invented evidence: its contradicting precision is 1.0 and 9 of its 10 errors are
`not_enough_evidence` with no record found.

**The fine-tuned model alone ties the hybrid on labeled test claims, 47/50 each** (macro-F1 0.9355 against 0.9418,
recall of contradicting 18/20 each). On the hand-written probes it was well behind on labeled claims: 24/32 against
29/32 on dev_probe and 34/42 against 40/42 on dev_probe2 (`freeze_dev_tables.json`), 10 of its 16 labeled errors there being the
right record judged wrongly, 8 of them numbers or dates (`freeze_error_causes.json`, ERROR_ANALYSIS.md). Part of that gap comes from changes to the hybrid made after those two probes were
read; on unseen dev_probe3 the gap was one claim labeled (27/29 against 28/29). On the test the fine-tuned model is right
on every disbursed, pct, closing and task_finish claim, and the two methods err on different claims. One of the hybrid's 47 right verdicts
(r01_c4) comes from a portfolio task where the test names an action-plan row. With 50 claims the test cannot separate
them. The hybrid stays the delivered verifier because it was chosen before the test, and its
comparison step does not depend on the model reading numbers.

**The zero-shot model is below the rules baseline: 35/50 against 40/50.** It is the only verifier that misjudges
disbursed amounts and ratings (disbursed 1/5, rating 2/7) and it calls 8 consistent claims contradicting. Fine-tuning on
claim–record pairs from train projects is what makes the NLI model useful here.

**Extraction: llm-v1 46/50 types and 44/50 values against 40/50 and 40/50 for regex-v2.** Both found every labeled
sentence with no spurious claim.

### 9-A.3 Error analysis

The delivered system errs on 3 of 50 claims end to end, and the hybrid on 3 of 50 labeled claims
(`test_error_causes.json`, `test_error_listing.json`):

- **Owners written as Arabic names where the records hold acronyms** (r02_c3, r06_c3). llm-v1 copies the name as
  written and no table maps it to the acronym, so r02_c3, a right owner, is compared as text and comes out
  contradicting. r06_c3 is a wrong owner (the sentence names another ministry than the record's MOPIC); the model
  scored the right action-plan row as unrelated (1 - P(neutral) = 0.00), below tau, so the verdict is
  `not_enough_evidence`, on labeled input as well, and the contradiction is missed. The training pairs write owners in
  Latin letters only, which is our reading of why.
- **A status claim matched to a portfolio task instead of the action-plan row** (r06_c4). Status claims are searched
  in both tables because a sentence often does not say which one it belongs to; here a task of the same project
  scored higher, and a consistent claim came out contradicting. This is a cost of searching both tables. The same
  search gave r01_c4 its right label from a portfolio task where the test names an action-plan row, so one of the
  right verdicts rests on a record the test does not name.
- **A claim whose given type leads to the original date** (r09_c2, labeled only). The sentence says the project is
  on schedule to close on a date; the test types it `closing_original` and labels it contradicting, describing it as
  an outdated date (the closing was extended). A verifier that takes the given type compares with the original date,
  which matches, so every verifier is wrong on labeled input. Both extractors typed it `closing`, and both pipelines
  are right end to end. Our reading is that the sentence presents the date as the current one; this is an
  interpretation, not a finding that the test is wrong.

No error of the delivered system is a misread number or date, and none involves a `none` claim: all 10 come out
`not_enough_evidence` for every verifier, including two that llm-v1 typed as indicators. The fine-tuned model alone
errs on r02_c3, r06_c3 and r09_c2; the zero-shot model mostly uses a neighbouring record, such as the PDO rating where
the claim is about implementation progress (5 ratings). llm-v1's six field errors are the two Arabic owner names, two
`none` claims typed indicator, one task status typed action_status (verified correctly anyway) and r09_c2.

### 9-A.4 Limits and risks

- **Small test.** 50 claims in 10 reports of 4 projects: one claim is 2 points of accuracy, and several types have
  one or two claims (closing_original 1, indicator 2, action_owner 2). The tie between the fine-tuned model and the
  hybrid, and the per-type rows, describe single cases.
- **Narrow wording.** The test reports are generated, and the same wording recurs across reports for ratings,
  statuses, owners and task dates (`test_error_listing.json`). The test checks little of the free wording the
  hand-written probes were written for; on those the delivered system's unseen score was 27/29 end to end
  (dev_probe3).
- **Seen development sets.** The hybrid was changed after reading the errors of dev_probe and dev_probe2, so its
  scores there are higher than unseen text would give. dev_hard was rewritten the same way as the training pairs.
- **Owners.** Owners written in another language or form than the records are not mapped, and on the test this
  produced a wrong contradicting verdict (r02_c3), which no development set had shown. A PMO reader should treat
  an owner verdict with care until a mapping table exists.
- **Wrong contradicting verdicts.** When the model picks a record that is about something else and it passes tau, a
  claim can come out contradicting (r06_c4 on the test; two such cases on development). Every verdict names the
  record it used, so a reader can check it.
- **Claims typed none.** The hybrid scores such a claim against every item record of its project; a statement about
  something the records do not hold could attach to a neighbouring record. It did not happen on the test (10/10) or
  on any development set, but the claims typed none in all these sets are few.
- **Open assumptions.** The latest report of a project is the evidence, and a number is consistent at the precision
  it is written at. Both are open questions for the team and are written in `settings.yaml`.
