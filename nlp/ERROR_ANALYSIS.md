# Error analysis (Member 2)

What each method got wrong on the development sets, and why, grouped by cause. Counts come from
`nlp/results/freeze_error_causes.json` (`python -m nlp.scripts.error_causes --prefix fz2`), which classifies every
wrong verdict of the freeze runs (labels `fz2-*`, commit bbc6398; no verdict differs from the `fz-*` runs of 77c997a)
and lists the claim ids; extraction errors come from the `extraction_details` of the `fz2-llm-v1` and `fz2-regex-v2`
result files.

dev_probe3 is not analysed here: its errors were not listed. It is not wholly unread: the verdict reasons of its u3
hybrid end-to-end run were scanned for the claims part 1c decided (s01-c5, s01-c6, with their record refs and values),
so it is no longer a fully clean check of a later fix. Its scores are in RESULTS.md.

## Final test

_To be filled after the final test, from the test result files._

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
