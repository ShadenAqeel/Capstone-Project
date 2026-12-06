# Error analysis (Member 2)

What each method got wrong on the final test and on the development sets, and why, grouped by cause. The test
section names its own sources. Development counts come from
`nlp/results/freeze_error_causes.json` (`python -m nlp.scripts.error_causes --prefix fz2`), which classifies every
wrong verdict of the freeze runs (labels `fz2-*`, commit bbc6398; no verdict differs from the `fz-*` runs of 77c997a)
and lists the claim ids; extraction errors come from the `extraction_details` of the `fz2-llm-v1` and `fz2-regex-v2`
result files.

dev_probe3 is not analysed here: its errors were not listed. It is not wholly unread: the verdict reasons of its u3
hybrid end-to-end run were scanned for the claims part 1c decided (s01-c5, s01-c6, with their record refs and values),
so it is no longer a fully clean check of a later fix. Its scores are in RESULTS.md.

## Final test

Sources: the result files `nlp/results/test_final-*.json` (tag `m2-final-1`, commit d4246af);
`nlp/results/test_error_listing.json`, written after the test, which gives each wrong verdict and each extraction
field error with its test sentence, labeled value, true record value and the test's evidence description; and
`nlp/results/test_error_causes.json` (`python -m nlp.scripts.test_error_causes`), which assigns each wrong verdict a
cause by the same fixed order as the development table below, reading only those two kinds of file. A record counts as
the right one when it is a record the test's evidence description names. No method was changed because of this
analysis.

### Causes, every verifier

| Verifier | Input | Wrong | extraction: type | extraction: value | no record found | wrong record | right record, wrong label |
|---|---|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled | 10/50 | 0 | 0 | 9 | 0 | 1 |
| nli-zero-shot | labeled | 15/50 | 0 | 0 | 5 | 10 | 0 |
| nli-finetuned | labeled | 3/50 | 0 | 0 | 2 | 0 | 1 |
| hybrid (delivered) | labeled | 3/50 | 0 | 0 | 1 | 1 | 1 |
| llm-v1 + hybrid (delivered system) | end to end | 3/50 | 0 | 2 | 0 | 1 | 0 |
| regex-v2 + rules-tfidf (baseline pipeline) | end to end | 16/50 | 9 | 0 | 7 | 0 | 0 |

No claim was missed by either extractor, so the "extraction: missed" column is left out.

### The delivered system and the hybrid, claim by claim

| Claim | Type | Gold, predicted | Wrong in | Cause |
|---|---|---|---|---|
| r02_c3 | action_owner | consistent, contradicting | end to end only | the owner is written in Arabic, the record holds an acronym. llm-v1 read the value as the Arabic name of the organisation; the hybrid chose the row the test names (responsibility ACC) and the rules compared the two as text. Nothing in `nlp/config/` maps an organisation's Arabic name to its acronym (terms.yaml maps ratings and statuses only). On labeled input the claim carries the value ACC from the test file and the hybrid is right |
| r06_c3 | action_owner | contradicting, not_enough_evidence | labeled and end to end | a real wrong owner (test error type "wrong owner"): the sentence names, in Arabic, a ministry whose acronym is MODEE (the labeled value), while the record holds MOPIC. The best candidate was the row the test names (the PMU's donor coordination, responsibility), but the model scored it 1 - P(neutral) = 0.00, below tau, so no record was used and the contradiction was missed. The training pairs write owners in Latin letters only (`nlp/verify/pairs.py`), so the model never saw an owner written as an Arabic name against an acronym; that the 0.00 comes from this is our reading, not something the files show. End to end the fixed-order count gives "extraction: value" (llm-v1 read the Arabic name), but the verdict and its reason are the same as on labeled input |
| r06_c4 | action_status | consistent, contradicting | labeled and end to end | wrong record: the claim is about an action-plan row (status Not Yet Due); the hybrid chose a portfolio task of the same project (demo_portfolio.csv G2, status Completed). Since step 4b a status claim is paired with the status records of both tables, because a sentence alone often cannot say which table an activity is in. This error is a cost of that choice, and it is a wrong contradicting |
| r09_c2 | closing_original | contradicting, consistent | labeled only | the sentence says the project is on schedule to close on 31 March 2025. The test types it closing_original and gives as evidence "orig_closing vs rev_closing" (closing extended to 2027-02-28). A verifier that takes the given type compares with the original closing date, which is 2025-03-31, and answers consistent; the fixed-order count gives "right record, wrong label". End to end, llm-v1 and regex-v2 both typed it closing, the comparison with the revised date gave contradicting, and both pipelines are right. Our reading is that the sentence presents the date as the current closing date, so a verifier cannot be right with the given type unless it ignores the type; the test describes the case as "outdated date (closing extended by an approved change)", and the system's own end-to-end reason says the claim gives the original closing date. The case is reported as an interpretation, not as an error in the test |

What it shows: of the delivered system's three errors, two are owners written in Arabic where the records hold
acronyms (r02_c3, a right owner judged wrong; r06_c3, a wrong owner the model did not connect to its row), and one is a
status matched to the wrong table. Of the two wrong contradicting verdicts, r06_c4 is of the kind the development
analysis already named (a chosen record that is about something else, as d05-c2 and q01-c6); r02_c3 is new: on
development, unmapped text values led to not_enough_evidence, never to contradicting. No error of either is a misread
number or date.

One right verdict also rests on the two-table search: r01_c4 (action_status, gold contradicting). The test names an
action-plan row (status Delayed); the hybrid, labeled and end to end, used a portfolio task of the same project
(demo_portfolio.csv A8, status In progress) and got the gold label from it. So the choice that costs r06_c4 also gives
r01_c4 its right label from a record the test does not name. This is the only such case among the 26 claims whose
test evidence the error listing shows; for the other 24 claims the listing gives no evidence to check against, so
other right verdicts from an unnamed record cannot be excluded.

### nli-finetuned and nli-zero-shot

- **nli-finetuned** errs on r02_c3 (it used the right row, ACC, and read the Arabic name as contradicting it,
  P = 1.00), r06_c3 (no record reached tau, as for the hybrid) and r09_c2 (no record reached tau: best orig_closing,
  1 - P(neutral) = 0.00). Two of its three are the owner claims; it makes no error of r06_c4's kind on this test, and on
  r01_c4 it used the action-plan row the test names.
- **nli-zero-shot** errs on 15. 10 use another record than the test names: 5 ratings judged against the PDO rating
  (pdo_curr) where the test names the implementation progress rating (ip_curr), and one each of action_status,
  action_owner, indicator, task_finish and task_status against a neighbouring row. 5 find no record reaching tau: 4
  disbursed amounts and r09_c2. Its 8 consistent claims judged contradicting all come from the wrong-record errors.

### The baseline's errors by cause

- **rules-tfidf, labeled (10/50)**: 9 are "no record found": no item of the latest report matched the claim's item
  (5 action_status, 2 action_owner, 2 indicator: r01_c3, r01_c4, r02_c3, r03_c3, r04_c3, r05_c3, r06_c3, r06_c4,
  r07_c4). The item names in the test sentences are Arabic translations of English record names (for example the
  indicator "Beneficiaries with access", written as the number of beneficiaries of improved water services), and they
  do not reach the TF-IDF similarity floor (every test item is quoted with «», so the whole-name rule, which runs only
  for an unquoted name, does not apply; `nlp/verify/rules.py`). The tenth is r09_c2, as above. It gives no wrong
  contradicting verdict.
- **regex-v2 + rules-tfidf, end to end (16/50)**: 9 are "extraction: type", a checkable sentence typed none and
  answered "The statement is not of a kind the records hold" (4 task_finish, 3 task_status, 2 action_owner: r02_c3,
  r02_c4, r03_c4, r05_c4, r06_c3, r07_c3, r08_c2, r08_c4, r10_c4): regex-v2 did not recognise the test's task and
  owner sentences as claims of those types. The other 7 are the labeled run's "no record found" errors on action statuses and indicators.
  regex-v2 typed r09_c2 closing, so the pipeline gets it right. All 16 errors are not_enough_evidence.

### Extraction field errors

- **llm-v1 (6 of 50 claims with a field error; type 46/50, value 44/50)**:
  - r02_c3, r06_c3 (action_owner, value): the owner read as the Arabic name written in the sentence; the label holds
    an acronym (ACC, which the record holds; MODEE, the named ministry's acronym, which the record does not hold). The prompt asks for the name of the responsible party copied exactly, not
    translated (`nlp/prompts/extract_v1.md`), the code keeps it as written, and no table maps the name.
  - r03_c5, r08_c5 (none typed indicator): a beneficiary satisfaction percentage and a monthly user count, neither
    held by any record. The hybrid still answered not_enough_evidence for both (best candidate 1 - P(neutral) = 0.00).
  - r03_c4 (task_status typed action_status): a status sentence about a portfolio task; the hybrid searches both
    tables for a status claim and verified it correctly against the task (A5).
  - r09_c2 (closing_original typed closing): counted as a type error against the label; the verdict that follows from
    it is the gold one (above).
- **regex-v2 (10 of 50; type 40/50, value 40/50)**: 9 checkable sentences typed none (4 task_finish, 3 task_status,
  2 action_owner) and r09_c2 typed closing.

### Limits of the test analysis

- The causes are assigned by a fixed order of checks; where the order gives a cause the verdict does not depend on
  (r06_c3 end to end), the table above says so.
- "Right record" is judged against the test's evidence description, which shortens some item names; a record counts
  when its item starts with the listed text.
- With 3 errors each, the delivered system's and the hybrid's error profiles are three cases, not rates.

## Development sets

### Causes, every verifier

A wrong verdict gets the first cause that applies: the claim was not extracted, extracted with the wrong type, or
with the wrong value (end to end only); no record was found (nothing matched, or no candidate reached tau); a record
was used but not the gold one; the gold record was used and the comparison or the model still decided wrongly.

| Set | Verifier | Input | Wrong | extraction: missed | extraction: type | extraction: value | no record found | wrong record | right record, wrong label |
|---|---|---|---|---|---|---|---|---|---|
| dev_hard | rules-tfidf (baseline) | labeled | 32/108 | 0 | 0 | 0 | 32 | 0 | 0 |
| dev_hard | nli-zero-shot | labeled | 32/108 | 0 | 0 | 0 | 9 | 14 | 9 |
| dev_hard | nli-finetuned | labeled | 4/108 | 0 | 0 | 0 | 1 | 1 | 2 |
| dev_hard | hybrid (delivered) | labeled | 2/108 | 0 | 0 | 0 | 1 | 1 | 0 |
| dev_hard | rules-tfidf (baseline) | end to end, llm-v1 | 33/108 | 0 | 0 | 3 | 30 | 0 | 0 |
| dev_hard | nli-zero-shot | end to end, llm-v1 | 32/108 | 0 | 0 | 1 | 9 | 14 | 8 |
| dev_hard | nli-finetuned | end to end, llm-v1 | 4/108 | 0 | 0 | 0 | 1 | 1 | 2 |
| dev_hard | hybrid (delivered) | end to end, llm-v1 | 5/108 | 0 | 0 | 3 | 1 | 1 | 0 |
| dev_hard | rules-tfidf (baseline) | end to end, regex-v2 | 42/108 | 0 | 31 | 0 | 11 | 0 | 0 |
| dev_probe | rules-tfidf (baseline) | labeled | 12/32 | 0 | 0 | 0 | 12 | 0 | 0 |
| dev_probe | nli-zero-shot | labeled | 13/32 | 0 | 0 | 0 | 5 | 7 | 1 |
| dev_probe | nli-finetuned | labeled | 8/32 | 0 | 0 | 0 | 4 | 0 | 4 |
| dev_probe | hybrid (delivered) | labeled | 3/32 | 0 | 0 | 0 | 3 | 0 | 0 |
| dev_probe | rules-tfidf (baseline) | end to end, llm-v1 | 12/32 | 0 | 2 | 0 | 10 | 0 | 0 |
| dev_probe | nli-zero-shot | end to end, llm-v1 | 14/32 | 0 | 2 | 0 | 5 | 6 | 1 |
| dev_probe | nli-finetuned | end to end, llm-v1 | 9/32 | 0 | 2 | 0 | 3 | 0 | 4 |
| dev_probe | hybrid (delivered) | end to end, llm-v1 | 3/32 | 0 | 1 | 0 | 2 | 0 | 0 |
| dev_probe | rules-tfidf (baseline) | end to end, regex-v2 | 16/32 | 0 | 16 | 0 | 0 | 0 | 0 |
| dev_probe2 | rules-tfidf (baseline) | labeled | 18/42 | 0 | 0 | 0 | 18 | 0 | 0 |
| dev_probe2 | nli-zero-shot | labeled | 17/42 | 0 | 0 | 0 | 6 | 6 | 5 |
| dev_probe2 | nli-finetuned | labeled | 8/42 | 0 | 0 | 0 | 1 | 1 | 6 |
| dev_probe2 | hybrid (delivered) | labeled | 2/42 | 0 | 0 | 0 | 0 | 2 | 0 |
| dev_probe2 | rules-tfidf (baseline) | end to end, llm-v1 | 18/42 | 0 | 6 | 0 | 12 | 0 | 0 |
| dev_probe2 | nli-zero-shot | end to end, llm-v1 | 19/42 | 0 | 6 | 0 | 5 | 3 | 5 |
| dev_probe2 | nli-finetuned | end to end, llm-v1 | 11/42 | 0 | 6 | 0 | 0 | 1 | 4 |
| dev_probe2 | hybrid (delivered) | end to end, llm-v1 | 2/42 | 0 | 1 | 0 | 0 | 1 | 0 |
| dev_probe2 | rules-tfidf (baseline) | end to end, regex-v2 | 25/42 | 0 | 24 | 0 | 1 | 0 | 0 |

### What the table shows

- **rules-tfidf (baseline): it misses evidence, it does not invent it.** All its labeled errors on the three sets are
  "no record found" (32/108, 12/32, 18/42): an item named in other words than the record (translated, shortened, no
  «quotes») reaches neither the whole-name rule nor the TF-IDF similarity floor, a rating that does not use the
  rating-kind words is not placed, and an indicator that does not say target or current is not placed. It then answers
  not_enough_evidence, never a wrong contradicting. With regex-v2 in front, most errors move to extraction: wrong type
  is 31 of 42 on dev_hard, 16 of 16 on dev_probe, 24 of 25 on dev_probe2, nearly always a checkable sentence typed none.
- **nli-zero-shot: wrong records and wrong directions.** On dev_hard 14 of its 32 labeled errors use another record
  than the gold one and 9 use the right record with the wrong label; the published model reads number agreement
  badly and often prefers a neighbouring row.
- **nli-finetuned: right record, wrong label, mostly numbers and dates.** Its labeled errors on dev_probe2 are 6 of 8
  "right record, wrong label": a disbursed amount, a percentage, two indicator values, a closing date and a task date
  read as agreeing or disagreeing against the record (q01-c2, q01-c5, q01-c7, q02-c2, q02-c3, q03-c3). On dev_probe
  4 of 8 are of this kind (two ratings, a percentage, an amount). This is the arithmetic weakness the plan expected;
  the hybrid leaves the comparison to the rules and does not make these errors.
- **hybrid (delivered): what is left is choosing the record.** Labeled: 2/108, 3/32, 2/42. End to end: 5/108, 3/32,
  2/42. No error of the hybrid is a wrong comparison of the right record.

### The hybrid's errors, claim by claim

| Set | Claim | Type | Gold, predicted | Input | Cause |
|---|---|---|---|---|---|
| dev_hard | d05-c2 | indicator | consistent, contradicting | labeled and end to end | wrong record: the model chose another indicator's target («guidelines» instead of «Response Plan») |
| dev_hard | d10-c1 | task_finish | contradicting, not_enough_evidence | labeled and end to end | no record reached tau (best 1 - P(neutral) 0.06) |
| dev_hard | d07-c3 | rating | contradicting, not_enough_evidence | end to end | llm-v1 read no rating value: the wording is not in terms.yaml |
| dev_hard | d08-c1, d14-c2 | task_status | contradicting / consistent, not_enough_evidence | end to end | llm-v1 read no status value: the wording is not in terms.yaml |
| dev_probe | p01-c4 | indicator | contradicting, not_enough_evidence | labeled and end to end | no record reached tau (best 0.01) |
| dev_probe | p03-c1 | action_status | consistent, not_enough_evidence | labeled; end to end typed none by llm-v1 | no record reached tau |
| dev_probe | p03-c4 | action_owner | contradicting, not_enough_evidence | labeled and end to end | no record reached tau |
| dev_probe2 | q01-c6 | indicator | consistent, contradicting | labeled and end to end | wrong record: the target of a neighbouring item (area of marwa improvement) instead of the gold one (area of mesqa improvement under implementation) |
| dev_probe2 | q04-c5 | action_status | consistent, not_enough_evidence | labeled; end to end typed none by llm-v1 | the action's status record did not reach tau, so part 1c searched the other kinds and chose the same action's owner row; no owner is named in the sentence, so not_enough_evidence |

The three dev_probe misses below tau were a recorded limit before part 1 (EXPERIMENTS.md, "Reading the step 4b
scores") and are not fixed: no retraining, no threshold change. Two errors (d05-c2, q01-c6) are wrong contradicting
verdicts, the costly kind for a PMO reader: in both, the model's chosen row passed tau but was not the row the
claim is about.

### Extraction errors (llm-v1 and regex-v2)

- **llm-v1** errs on 4/108 claims of dev_hard, 2/32 of dev_probe and 8/42 of dev_probe2 (type or value against the
  label). On dev_probe2 all 8 are a checkable sentence typed none (4 indicators, 3 action statuses, 1 task status);
  on dev_probe one action status is typed none and one typed task_status; on dev_hard three values are not read
  because the rating or status wording is not in terms.yaml (d07-c3, d08-c1, d14-c2) and one action is typed as a
  task (d11-x1). Part 1c lets the hybrid verify most of the claims typed none on dev_probe2 anyway (seven verdicts
  changed, EXPERIMENTS.md "Reading the part 1 scores").
- **regex-v2** errs on 38/108, 20/32 and 27/42, nearly all by typing a checkable sentence none: its keyword lists
  were written beside the development templates and do not cover free wording (indicator, rating, task status and
  task finish sentences most often).

### Limits of this analysis

- dev_probe and dev_probe2 are seen sets: part 1 and the earlier rounds were written after their errors were read,
  so their error counts are lower than unseen text would give. dev_hard part A chose the thresholds.
- The causes are assigned by a fixed order of checks, not by reading each case; "wrong record" for a gold
  not_enough_evidence claim would mean any record used (none occurs for the hybrid).
- All development text was written or rewritten for this project (by hand, or by Claude models for dev_hard); the
  test reports are another writer's.
