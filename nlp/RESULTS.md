# Results (Member 2: extraction and verification)

Every number below is copied from a file in `nlp/results/`: the development tables from `freeze_dev_tables.json`
(written by `python -m nlp.scripts.freeze_tables --prefix fz2`), which names the result file of every row; the
first-sight column of the summary from the s4b, pa and u3 result files (EXPERIMENTS.md, step 4b and part 2 rows). Counts are given beside
percentages, because the sets are small: one claim is one claim in 29 on dev_probe3.

## The frozen configuration

Declared in `nlp/config/settings.yaml` (`final:`) at commit 77c997a. After the review, commit bbc6398 changed the hybrid's
owner reading and the test scripts; every development run below comes from bbc6398 (labels `fz2-*`, clean tree), and
no verdict differs from the 77c997a runs (`fz-*`).

| Function | Delivered method | Baseline | Also scored |
|---|---|---|---|
| `extract_claims` | llm-v1 (Claude Haiku names sentence and type; code reads the value) | regex-v2 | |
| `verify` | hybrid (fine-tuned NLI chooses the record, rules compare) | rules-tfidf | nli-zero-shot, nli-finetuned |

Open assumptions, as implemented: the project's latest report is the evidence; a number is consistent when the record,
rounded to the precision the claim writes, equals it.

## Final test

The test numbers below are copied from the nine `nlp/results/test_final-*.json` files named in each table; the run
count from `nlp/results/TEST_RUNS.md`. The test is 10 Arabic reports with 50 labeled claims: 20 consistent, 20
contradicting, 10 not enough evidence (the `support` of each label in every verification file). Claims by type, from
the denominators of `correct_by_claim_type`: rating 7, closing 6, disbursed 5, pct 5, action_status 5, task_finish 4,
task_status 3, action_owner 2, indicator 2, closing_original 1, none 10. One claim moves accuracy by 2 points.

### Number of test runs

One run per method, nine in all, plus one export of the delivered system's outputs. Eight runs and the export were
made by `nlp/scripts/final_test.sh` on tag `m2-final-1`, commit d4246af, on 2026-12-06 (`TEST_RUNS.md`: each of these
labels has one "started" line and one result line, and no method was started twice); their result files record
`"dirty": false` and `"final_tag": "m2-final-1"`. Between the freeze runs (bbc6398) and the tag, no method code, prompt
or setting changed: only the scripts that build the development tables and error causes did. Nothing was changed after
the test.

The ninth run, `final-system-regex-hybrid` (regex-v2 + hybrid end to end), was added after the freeze, at Member 4's
request: it is the pipeline the site uses without an API key. It was run once on tag `m2-final-2`, commit 518fcdb, whose
method files are identical to m2-final-1 (`git diff m2-final-1 m2-final-2` on nlp/verify, nlp/extract, nlp/textnorm.py,
nlp/api.py, nlp/config, nlp/prompts and nlp/evalkit is empty; between the tags only write-up scripts were added). The pairing was added after the first test, when that test's errors had already been listed (`test_error_listing.json`); nothing was tuned for it. It was run directly with `nlp.evalkit.run`, so
`TEST_RUNS.md` holds its result line only; its result file records `"dirty": false` and `"final_tag": "m2-final-2"`.
Its development runs (`fz-system-regex-hybrid`, EXPERIMENTS.md step 6 rows) were made before the test run.

### Extraction (test)

| Extractor | Precision | Recall | Type | Value | Project | All fields | Result file |
|---|---|---|---|---|---|---|---|
| llm-v1 (delivered) | 1.0 | 1.0 (50/50) | 46/50 (0.92) | 44/50 (0.88) | 1.0 | 0.88 | test_final-llm-v1_20261206-104357.json |
| regex-v2 (baseline) | 1.0 | 1.0 (50/50) | 40/50 (0.8) | 40/50 (0.8) | 1.0 | 0.8 | test_final-regex-v2_20261206-104314.json |

A value counts only when the type is right too (`nlp/evalkit/metrics.py`). Both found every labeled sentence and
nothing else (no spurious claim). regex-v2 runs as `nlp.extract.regex_v1:extract`, the file's `extractor` field (the
name regex-v2 is the module after the step 2 review, `settings.yaml`). The errors are listed in ERROR_ANALYSIS.md: 9 of
regex-v2's 10 are a checkable sentence typed none; llm-v1's 6 are two owners read as Arabic names where the label holds
an acronym, two none claims typed indicator, one task status typed action_status and r09_c2.

### Verification, labeled claims (test)

Each verifier gets the 50 test claims as labeled (sentence, project, type, value), so extraction plays no part.

| Verifier | Correct | Accuracy | Macro-F1 | Recall contradicting | Result file |
|---|---|---|---|---|---|
| rules-tfidf (baseline) | 40/50 | 0.8 | 0.7927 | 0.7 (14/20) | test_final-rules-tfidf_20261206-104359.json |
| nli-zero-shot | 35/50 | 0.7 | 0.7076 | 0.75 (15/20) | test_final-nli-zero-shot_20261206-104411.json |
| nli-finetuned | 47/50 | 0.94 | 0.9355 | 0.9 (18/20) | test_final-nli-finetuned_20261206-104419.json |
| hybrid (delivered) | 47/50 | 0.94 | 0.9418 | 0.9 (18/20) | test_final-hybrid_20261206-104431.json |

Per label (precision / recall / F1; support 20, 20, 10)

| Verifier | consistent | contradicting | not_enough_evidence |
|---|---|---|---|
| rules-tfidf (baseline) | 0.9412 / 0.8 / 0.8649 | 1.0 / 0.7 / 0.8235 | 0.5263 / 1.0 / 0.6897 |
| nli-zero-shot | 0.8333 / 0.5 / 0.625 | 0.6522 / 0.75 / 0.6977 | 0.6667 / 1.0 / 0.8 |
| nli-finetuned | 1.0 / 0.95 / 0.9744 | 0.9474 / 0.9 / 0.9231 | 0.8333 / 1.0 / 0.9091 |
| hybrid (delivered) | 0.95 / 0.95 / 0.95 | 0.9474 / 0.9 / 0.9231 | 0.9091 / 1.0 / 0.9524 |

Confusion (rows: gold; columns: predicted consistent, contradicting, not_enough_evidence)

| Verifier | gold consistent (20) | gold contradicting (20) | gold not_enough_evidence (10) |
|---|---|---|---|
| rules-tfidf (baseline) | 16, 0, 4 | 1, 14, 5 | 0, 0, 10 |
| nli-zero-shot | 10, 8, 2 | 2, 15, 3 | 0, 0, 10 |
| nli-finetuned | 19, 1, 0 | 0, 18, 2 | 0, 0, 10 |
| hybrid (delivered) | 19, 1, 0 | 1, 18, 1 | 0, 0, 10 |

Correct by claim type

| Verifier | disbursed | pct | closing | closing_original | rating | indicator | action_status | action_owner | task_finish | task_status | none |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rules-tfidf (baseline) | 5/5 | 5/5 | 6/6 | 0/1 | 7/7 | 0/2 | 0/5 | 0/2 | 4/4 | 3/3 | 10/10 |
| nli-zero-shot | 1/5 | 5/5 | 6/6 | 0/1 | 2/7 | 1/2 | 4/5 | 1/2 | 3/4 | 2/3 | 10/10 |
| nli-finetuned | 5/5 | 5/5 | 6/6 | 0/1 | 7/7 | 2/2 | 5/5 | 0/2 | 4/4 | 3/3 | 10/10 |
| hybrid (delivered) | 5/5 | 5/5 | 6/6 | 0/1 | 7/7 | 2/2 | 4/5 | 1/2 | 4/4 | 3/3 | 10/10 |

### End to end (test)

The extractor reads the 10 reports; its claims are matched to the labeled sentences and verified.

| Pipeline | Correct | Accuracy | Macro-F1 | Recall contradicting | Result file |
|---|---|---|---|---|---|
| llm-v1 + hybrid (delivered system) | 47/50 | 0.94 | 0.9422 | 0.95 (19/20) | test_final-system-llm-hybrid_20261206-104433.json |
| regex-v2 + rules-tfidf (baseline pipeline) | 34/50 | 0.68 | 0.6844 | 0.55 (11/20) | test_final-system-regex-rules-tfidf_20261206-104433.json |
| regex-v2 + hybrid (added after the freeze) | 47/50 | 0.94 | 0.9355 | 0.95 (19/20) | test_final-system-regex-hybrid_20261206-164604.json |

Added after the freeze, at Member 4's request: the pipeline the site uses without an API key; run once on tag m2-final-2, whose method files are identical to m2-final-1.

| Pipeline | consistent (P / R / F1) | contradicting (P / R / F1) | not_enough_evidence (P / R / F1) | Confusion: gold consistent, contradicting, not_enough_evidence |
|---|---|---|---|---|
| llm-v1 + hybrid | 1.0 / 0.9 / 0.9474 | 0.9048 / 0.95 / 0.9268 | 0.9091 / 1.0 / 0.9524 | 18, 2, 0 / 0, 19, 1 / 0, 0, 10 |
| regex-v2 + rules-tfidf | 1.0 / 0.65 / 0.7879 | 1.0 / 0.55 / 0.7097 | 0.3846 / 1.0 / 0.5556 | 13, 0, 7 / 0, 11, 9 / 0, 0, 10 |
| regex-v2 + hybrid (added after the freeze) | 1.0 / 0.9 / 0.9474 | 0.95 / 0.95 / 0.95 | 0.8333 / 1.0 / 0.9091 | 18, 1, 1 / 0, 19, 1 / 0, 0, 10 |

| Pipeline | disbursed | pct | closing | closing_original | rating | indicator | action_status | action_owner | task_finish | task_status | none |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llm-v1 + hybrid | 5/5 | 5/5 | 6/6 | 1/1 | 7/7 | 2/2 | 4/5 | 0/2 | 4/4 | 3/3 | 10/10 |
| regex-v2 + rules-tfidf | 5/5 | 5/5 | 6/6 | 1/1 | 7/7 | 0/2 | 0/5 | 0/2 | 0/4 | 0/3 | 10/10 |
| regex-v2 + hybrid (added after the freeze) | 5/5 | 5/5 | 6/6 | 1/1 | 7/7 | 2/2 | 4/5 | 0/2 | 4/4 | 3/3 | 10/10 |

The outputs file of the delivered system over the same reports (`nlp/outputs/final_outputs.json`, llm-v1 + hybrid)
counts 18 consistent, 21 contradicting and 11 not_enough_evidence, the same distribution as the predicted column sums
of the llm-v1 + hybrid row of the end-to-end confusion above.

### What the test shows

- **Delivered system against the baseline pipeline, end to end: 47/50 against 34/50.** The difference is in the item
  claims. On the report fields (disbursed, pct, closing, closing_original, rating: 24 claims) both pipelines are
  right on every claim. On action statuses, indicators and task claims the baseline pipeline is right on 0 of 14
  (0/5, 0/2, 0/4, 0/3), the delivered system on 13 of 14. Both miss the two owner claims (0/2). Recall of
  contradicting is 19/20 against 11/20.
- **Labeled claims: the hybrid 47/50, the rules baseline 40/50.** The rules baseline misses evidence rather than
  inventing it: 9 of its 10 errors are not_enough_evidence because no item of the latest report matched the claim
  (contradicting precision 1.0), all on action items and indicators, whose record names are English and whose test
  sentences are Arabic. The tenth is r09_c2.
- **The fine-tuned model alone ties the hybrid on labeled test claims (47/50 each)**, with macro-F1 0.9355 against
  0.9418 and the same recall of contradicting (18/20). On the hand-written probes it was far behind on labeled claims
  (24/32 against 29/32 on dev_probe, 34/42 against 40/42 on dev_probe2, tables below); 10 of its 16 labeled errors
  there are the right record judged wrongly, 8 of them numbers or dates (ERROR_ANALYSIS.md). Part of that gap is the hybrid's own later changes,
  made after those two sets' errors were read; on unseen dev_probe3 the gap is one claim labeled (27/29 against
  28/29) and two end to end (25/29 against 27/29). On the test the fine-tuned model is right on every disbursed, pct,
  closing and task_finish claim. The two methods err on different claims, and one of the hybrid's 47 right verdicts
  (r01_c4) comes from a portfolio task where the test names an action-plan row (ERROR_ANALYSIS.md). With 50 claims
  the test cannot separate them.
- **nli-zero-shot is below the rules baseline: 35/50 against 40/50.** It is the only verifier that errs on
  disbursed amounts and ratings (disbursed 1/5, rating 2/7), and it gives 8 gold consistent claims a contradicting verdict. On development it
  was level with or near the baseline (76/108 each on dev_hard; 22/29 against 21/29 on dev_probe3).
- **No verifier errs on a none claim (10/10 each, labeled and end to end).** The risk of part 1c (a none claim
  attached to a neighbouring record) did not occur: llm-v1 typed two of them indicator, and the hybrid still answered
  not_enough_evidence for both.
- **closing_original (1 claim, r09_c2)** is wrong for every verifier on labeled claims and right for both pipelines
  end to end. Its sentence says the project is on schedule to close on a date; both extractors typed it closing, and
  the comparison with the revised closing date gives the gold label. See ERROR_ANALYSIS.md.
- **Wrong contradicting verdicts**, the costly kind for a PMO reader: the delivered system gives 2 (r02_c3, r06_c4),
  the baseline pipeline none. The baseline pipeline pays for this with 16 not_enough_evidence verdicts on claims that
  have evidence.

- **regex-v2 + hybrid (added after the freeze) ties the delivered system on the test, 47/50 each, and is clearly
  behind it on the hand-written probes.** The pairing was added after the first test, when that test's errors had already been listed (`test_error_listing.json`); nothing was tuned for it. On the test both pipelines are
  wrong on the same three claims (r02_c3, r06_c3, r06_c4), with recall of contradicting 19/20 each. They differ on
  r02_c3 only: llm-v1 copies the Arabic owner name and the hybrid calls it contradicting, while regex-v2's claim gets
  not_enough_evidence, so the regex pipeline gives 1 wrong contradicting verdict against 2. regex-v2 still types 10
  claims wrongly, but the hybrid gives 8 of them the gold verdict (`pipeline_compare.json`). 7 of the 8 were typed none and matched to the closest record (part 1c: r02_c4, r03_c4, r05_c4, r07_c3, r08_c2, r08_c4, r10_c4, whose verdict reasons in the result file begin "The claim was typed none; the closest record"); the eighth is r09_c2 (typed
  closing where the label has closing_original; `test_final-system-regex-hybrid_20261206-164604.json`). On the hand-written probes, end to end, it is right on 23/32 (0.7188), 33/42 (0.7857)
  and 20/29 (0.6897) against 29/32 (0.9062), 40/42 (0.9524) and 27/29 (0.931) for llm-v1 + hybrid (dev_probe,
  dev_probe2, dev_probe3); recall of contradicting there is 7/12, 12/15 and 4/9 against 10/12, 15/15 and 8/9. On
  dev_hard part B, rewritten by Claude Sonnet rather than by hand, it is 45/53 (0.8491) against 52/53 (0.9811)
  (`pipeline_compare.json`). dev_probe3 is the probe that was unseen, the fairest of the three; on dev_probe and
  dev_probe2 the shared verifier was changed after reading their errors, which helps both pipelines. The test's
  generated wording recurs across reports (see below), which suits regex patterns; the probes' free wording does
  not. Our reading of the two sets of numbers is that the tie holds for template-like text only: without an API key
  the site matches the delivered system on test-like reports and loses several
  claims per probe on freely written ones.

### Limits of the test

- 50 claims, 10 reports, 4 projects. One claim is 2 points of accuracy; several types have 1 or 2 claims
  (closing_original 1, indicator 2, action_owner 2), so the per-type rows describe single cases.
- The test reports are generated (SPEC section 2: `generate_demo.py` builds the test). In the error listing the same
  wording recurs across reports for ratings, action and task statuses, owners and task dates, so the test checks
  little of the free wording the probes were written to check.
- The test was scored once, at the tag, and nothing was changed after it. Of the development sets only dev_probe3
  was also unseen when first scored; dev_probe and dev_probe2 shaped the hybrid.

## Development tables

### What each set can tell

| Set | Claims | Written by | Status at the freeze |
|---|---|---|---|
| dev_hard | 108 (part B: 53) | development claims rewritten by Claude Sonnet, values checked by Claude Opus | thresholds were chosen on part A; part B is reported apart. Not independent of the training pairs (EXPERIMENTS.md, "Reading the step 4 scores") |
| dev_probe | 32 | by hand, outside this repository's builders | seen: its errors shaped step 4b rounds 1 and 2 |
| dev_probe2 | 42 | by hand | seen: its errors were read after round B; part 1 was written after that |
| dev_probe3 | 29 | by hand | unseen when scored at the part 1 code (u3 rows), rescored with no verdict change at the freeze (fz, fz2). Its claims and errors were not listed, but the verdict reasons of the u3 hybrid end-to-end run were scanned for the claims part 1c decided (s01-c5, s01-c6: ids, record refs and values). Nothing was changed because of them |

The original development set (`dev`, 100 claims) follows the rules the verifiers implement and cannot separate the
methods; its scores are in EXPERIMENTS.md (p1 rows) and not repeated here.

### Summary: delivered system against the baseline pipeline, end to end

| Set | llm-v1 + hybrid | llm-v1 + hybrid when the set was first scored | regex-v2 + rules-tfidf | llm-v1 + nli-finetuned (development only) |
|---|---|---|---|---|
| dev_hard | 103/108 (0.9537) | | 66/108 (0.6111) | 104/108 (0.963) |
| dev_hard part B | 52/53 (0.9811) | | 31/53 (0.5849) | 53/53 (1.0) |
| dev_probe (seen) | 29/32 (0.9062) | 25/32 (s4b) | 16/32 (0.5) | 23/32 (0.7188) |
| dev_probe2 (seen) | 40/42 (0.9524) | 33/42 (pa) | 17/42 (0.4048) | 31/42 (0.7381) |
| dev_probe3 (unseen) | 27/29 (0.931) | 27/29 (u3) | 14/29 (0.4828) | 25/29 (0.8621) |

On dev_hard the fine-tuned model alone is one claim ahead of the hybrid end to end (104/108 against 103/108; part B
53/53 against 52/53): the hybrid inherits three llm-v1 value errors that the model, reading the sentence itself,
does not need (ERROR_ANALYSIS.md). The hybrid was changed after reading the errors of dev_probe and dev_probe2 and the
baselines were not, so only the first-sight column compares fairly there; on unseen dev_probe3 the hybrid is ahead
(27/29 against 25/29 for the fine-tuned model and 14/29 for the baseline pipeline). dev_hard was rewritten in the same
way as the training pairs, which favours the fine-tuned model there. dev_probe3 holds no action_status or action_owner
claim, so those branches were never checked on unseen text.

A known risk of part 1c (the record decides the type): a claim typed none is scored against every item record of its
project, and when the best one reaches tau its number, date or status word is read from the sentence. A statement
about something the records do not hold can thus attach to a neighbouring record and come out contradicting. No gold
none claim did so on any development set (3 on dev_probe3, unseen), but the test holds more none claims than all
the probes together (SPEC section 2). Owners are never read this way.

### Per set

#### dev_hard

Extraction

| Extractor | Precision | Recall | Type | Value | All fields | Result file |
|---|---|---|---|---|---|---|
| llm-v1 | 1.0 | 1.0 (108/108) | 107/108 | 104/108 | 0.963 | dev_hard_fz2-llm-v1_20261206-102943.json |
| regex-v2 | 0.8438 | 1.0 (108/108) | 70/108 | 70/108 | 0.6481 | dev_hard_fz2-regex-v2_20261206-102944.json |

Part B, type and value right: llm-v1 51/53, regex-v2 39/53

Verification

| Verifier | Input | Correct | Accuracy | Macro-F1 | Recall contradicting | Part B correct (accuracy) |
|---|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled claims | 76/108 | 0.7037 | 0.7121 | 0.6 | 37/53 (0.6981) |
| rules-tfidf (baseline) | end to end, llm-v1 | 75/108 | 0.6944 | 0.7032 | 0.575 | 37/53 (0.6981) |
| rules-tfidf (baseline) | end to end, regex-v2 | 66/108 | 0.6111 | 0.6162 | 0.5 | 31/53 (0.5849) |
| nli-zero-shot | labeled claims | 76/108 | 0.7037 | 0.7021 | 0.825 | 41/53 (0.7736) |
| nli-zero-shot | end to end, llm-v1 | 76/108 | 0.7037 | 0.7021 | 0.825 | 41/53 (0.7736) |
| nli-finetuned | labeled claims | 104/108 | 0.963 | 0.9646 | 0.925 | 53/53 (1.0) |
| nli-finetuned | end to end, llm-v1 | 104/108 | 0.963 | 0.9646 | 0.925 | 53/53 (1.0) |
| hybrid (delivered) | labeled claims | 106/108 | 0.9815 | 0.9817 | 0.975 | 53/53 (1.0) |
| hybrid (delivered) | end to end, llm-v1 | 103/108 | 0.9537 | 0.9526 | 0.925 | 52/53 (0.9811) |

Correct by claim type

| Verifier | Input | disbursed | pct | closing | closing_original | rating | indicator | action_status | action_owner | task_finish | task_status | none |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled | 10/10 | 10/10 | 10/10 | 10/10 | 6/10 | 5/15 | 2/6 | 0/4 | 1/6 | 3/8 | 19/19 |
| rules-tfidf (baseline) | e2e llm-v1 | 10/10 | 10/10 | 10/10 | 10/10 | 5/10 | 5/15 | 2/6 | 0/4 | 1/6 | 3/8 | 19/19 |
| rules-tfidf (baseline) | e2e regex-v2 | 9/10 | 10/10 | 8/10 | 8/10 | 2/10 | 5/15 | 2/6 | 0/4 | 1/6 | 2/8 | 19/19 |
| nli-zero-shot | labeled | 6/10 | 10/10 | 8/10 | 7/10 | 3/10 | 7/15 | 5/6 | 4/4 | 3/6 | 4/8 | 19/19 |
| nli-zero-shot | e2e llm-v1 | 6/10 | 10/10 | 8/10 | 7/10 | 3/10 | 7/15 | 5/6 | 4/4 | 3/6 | 4/8 | 19/19 |
| nli-finetuned | labeled | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 12/15 | 6/6 | 4/4 | 5/6 | 8/8 | 19/19 |
| nli-finetuned | e2e llm-v1 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 12/15 | 6/6 | 4/4 | 5/6 | 8/8 | 19/19 |
| hybrid (delivered) | labeled | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 14/15 | 6/6 | 4/4 | 5/6 | 8/8 | 19/19 |
| hybrid (delivered) | e2e llm-v1 | 10/10 | 10/10 | 10/10 | 10/10 | 9/10 | 14/15 | 6/6 | 4/4 | 5/6 | 6/8 | 19/19 |

#### dev_probe

Extraction

| Extractor | Precision | Recall | Type | Value | All fields | Result file |
|---|---|---|---|---|---|---|
| llm-v1 | 1.0 | 1.0 (32/32) | 30/32 | 30/32 | 0.9375 | dev_probe_fz2-llm-v1_20261206-103000.json |
| regex-v2 | 0.9143 | 1.0 (32/32) | 12/32 | 12/32 | 0.375 | dev_probe_fz2-regex-v2_20261206-103000.json |

Verification

| Verifier | Input | Correct | Accuracy | Macro-F1 | Recall contradicting |
|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled claims | 20/32 | 0.625 | 0.6313 | 0.5 |
| rules-tfidf (baseline) | end to end, llm-v1 | 20/32 | 0.625 | 0.6313 | 0.5 |
| rules-tfidf (baseline) | end to end, regex-v2 | 16/32 | 0.5 | 0.5095 | 0.3333 |
| nli-zero-shot | labeled claims | 19/32 | 0.5938 | 0.5963 | 0.6667 |
| nli-zero-shot | end to end, llm-v1 | 18/32 | 0.5625 | 0.5623 | 0.5833 |
| nli-finetuned | labeled claims | 24/32 | 0.75 | 0.7488 | 0.6667 |
| nli-finetuned | end to end, llm-v1 | 23/32 | 0.7188 | 0.7139 | 0.5833 |
| hybrid (delivered) | labeled claims | 29/32 | 0.9062 | 0.8907 | 0.8333 |
| hybrid (delivered) | end to end, llm-v1 | 29/32 | 0.9062 | 0.8907 | 0.8333 |

Correct by claim type

| Verifier | Input | disbursed | pct | closing | closing_original | rating | indicator | action_status | action_owner | task_finish | task_status | none |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled | 3/3 | 2/2 | 2/2 | 2/2 | 5/5 | 2/6 | 1/3 | 0/2 | 0/2 | 1/3 | 2/2 |
| rules-tfidf (baseline) | e2e llm-v1 | 3/3 | 2/2 | 2/2 | 2/2 | 5/5 | 2/6 | 1/3 | 0/2 | 0/2 | 1/3 | 2/2 |
| rules-tfidf (baseline) | e2e regex-v2 | 2/3 | 2/2 | 2/2 | 1/2 | 2/5 | 2/6 | 1/3 | 0/2 | 1/2 | 1/3 | 2/2 |
| nli-zero-shot | labeled | 2/3 | 2/2 | 1/2 | 1/2 | 2/5 | 4/6 | 2/3 | 1/2 | 1/2 | 1/3 | 2/2 |
| nli-zero-shot | e2e llm-v1 | 2/3 | 2/2 | 1/2 | 1/2 | 2/5 | 4/6 | 1/3 | 1/2 | 1/2 | 1/3 | 2/2 |
| nli-finetuned | labeled | 2/3 | 1/2 | 1/2 | 2/2 | 3/5 | 5/6 | 2/3 | 1/2 | 2/2 | 3/3 | 2/2 |
| nli-finetuned | e2e llm-v1 | 2/3 | 1/2 | 1/2 | 2/2 | 3/5 | 5/6 | 1/3 | 1/2 | 2/2 | 3/3 | 2/2 |
| hybrid (delivered) | labeled | 3/3 | 2/2 | 2/2 | 2/2 | 5/5 | 5/6 | 2/3 | 1/2 | 2/2 | 3/3 | 2/2 |
| hybrid (delivered) | e2e llm-v1 | 3/3 | 2/2 | 2/2 | 2/2 | 5/5 | 5/6 | 2/3 | 1/2 | 2/2 | 3/3 | 2/2 |

#### dev_probe2

Extraction

| Extractor | Precision | Recall | Type | Value | All fields | Result file |
|---|---|---|---|---|---|---|
| llm-v1 | 1.0 | 1.0 (42/42) | 34/42 | 34/42 | 0.8095 | dev_probe2_fz2-llm-v1_20261206-103016.json |
| regex-v2 | 0.913 | 1.0 (42/42) | 15/42 | 15/42 | 0.3571 | dev_probe2_fz2-regex-v2_20261206-103016.json |

Verification

| Verifier | Input | Correct | Accuracy | Macro-F1 | Recall contradicting |
|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled claims | 24/42 | 0.5714 | 0.5802 | 0.4667 |
| rules-tfidf (baseline) | end to end, llm-v1 | 24/42 | 0.5714 | 0.5802 | 0.4667 |
| rules-tfidf (baseline) | end to end, regex-v2 | 17/42 | 0.4048 | 0.4139 | 0.2667 |
| nli-zero-shot | labeled claims | 25/42 | 0.5952 | 0.5752 | 0.7333 |
| nli-zero-shot | end to end, llm-v1 | 23/42 | 0.5476 | 0.546 | 0.5333 |
| nli-finetuned | labeled claims | 34/42 | 0.8095 | 0.8279 | 0.6667 |
| nli-finetuned | end to end, llm-v1 | 31/42 | 0.7381 | 0.7273 | 0.6 |
| hybrid (delivered) | labeled claims | 40/42 | 0.9524 | 0.9495 | 1.0 |
| hybrid (delivered) | end to end, llm-v1 | 40/42 | 0.9524 | 0.9495 | 1.0 |

Correct by claim type

| Verifier | Input | disbursed | pct | closing | closing_original | rating | indicator | action_status | action_owner | task_finish | task_status | none |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled | 3/3 | 3/3 | 3/3 | 2/2 | 5/6 | 1/8 | 1/4 | 0/2 | 1/3 | 2/5 | 3/3 |
| rules-tfidf (baseline) | e2e llm-v1 | 3/3 | 3/3 | 3/3 | 2/2 | 5/6 | 1/8 | 1/4 | 0/2 | 1/3 | 2/5 | 3/3 |
| rules-tfidf (baseline) | e2e regex-v2 | 2/3 | 3/3 | 1/3 | 2/2 | 2/6 | 1/8 | 1/4 | 0/2 | 0/3 | 2/5 | 3/3 |
| nli-zero-shot | labeled | 1/3 | 2/3 | 1/3 | 2/2 | 4/6 | 4/8 | 2/4 | 2/2 | 3/3 | 1/5 | 3/3 |
| nli-zero-shot | e2e llm-v1 | 1/3 | 2/3 | 1/3 | 2/2 | 4/6 | 2/8 | 2/4 | 2/2 | 3/3 | 1/5 | 3/3 |
| nli-finetuned | labeled | 2/3 | 2/3 | 2/3 | 2/2 | 6/6 | 5/8 | 3/4 | 2/2 | 2/3 | 5/5 | 3/3 |
| nli-finetuned | e2e llm-v1 | 2/3 | 2/3 | 2/3 | 2/2 | 6/6 | 4/8 | 2/4 | 2/2 | 2/3 | 4/5 | 3/3 |
| hybrid (delivered) | labeled | 3/3 | 3/3 | 3/3 | 2/2 | 6/6 | 7/8 | 3/4 | 2/2 | 3/3 | 5/5 | 3/3 |
| hybrid (delivered) | e2e llm-v1 | 3/3 | 3/3 | 3/3 | 2/2 | 6/6 | 7/8 | 3/4 | 2/2 | 3/3 | 5/5 | 3/3 |

#### dev_probe3

Extraction

| Extractor | Precision | Recall | Type | Value | All fields | Result file |
|---|---|---|---|---|---|---|
| llm-v1 | 1.0 | 1.0 (29/29) | 24/29 | 23/29 | 0.7931 | dev_probe3_fz2-llm-v1_20261206-103032.json |
| regex-v2 | 0.9062 | 1.0 (29/29) | 9/29 | 9/29 | 0.3103 | dev_probe3_fz2-regex-v2_20261206-103032.json |

Verification

| Verifier | Input | Correct | Accuracy | Macro-F1 | Recall contradicting |
|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled claims | 21/29 | 0.7241 | 0.7328 | 0.6667 |
| rules-tfidf (baseline) | end to end, llm-v1 | 21/29 | 0.7241 | 0.7328 | 0.6667 |
| rules-tfidf (baseline) | end to end, regex-v2 | 14/29 | 0.4828 | 0.4673 | 0.2222 |
| nli-zero-shot | labeled claims | 22/29 | 0.7586 | 0.7609 | 0.7778 |
| nli-zero-shot | end to end, llm-v1 | 22/29 | 0.7586 | 0.7609 | 0.7778 |
| nli-finetuned | labeled claims | 27/29 | 0.931 | 0.925 | 0.8889 |
| nli-finetuned | end to end, llm-v1 | 25/29 | 0.8621 | 0.8489 | 0.7778 |
| hybrid (delivered) | labeled claims | 28/29 | 0.9655 | 0.9568 | 1.0 |
| hybrid (delivered) | end to end, llm-v1 | 27/29 | 0.931 | 0.9153 | 0.8889 |

Correct by claim type

| Verifier | Input | disbursed | pct | closing | closing_original | rating | indicator | action_status | action_owner | task_finish | task_status | none |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules-tfidf (baseline) | labeled | 3/3 | 2/2 | 3/3 | 2/2 | 5/5 | 2/4 | - | - | 0/2 | 1/5 | 3/3 |
| rules-tfidf (baseline) | e2e llm-v1 | 3/3 | 2/2 | 3/3 | 2/2 | 5/5 | 2/4 | - | - | 0/2 | 1/5 | 3/3 |
| rules-tfidf (baseline) | e2e regex-v2 | 3/3 | 1/2 | 1/3 | 2/2 | 1/5 | 2/4 | - | - | 0/2 | 1/5 | 3/3 |
| nli-zero-shot | labeled | 3/3 | 1/2 | 3/3 | 2/2 | 4/5 | 2/4 | - | - | 1/2 | 3/5 | 3/3 |
| nli-zero-shot | e2e llm-v1 | 3/3 | 1/2 | 3/3 | 2/2 | 4/5 | 2/4 | - | - | 1/2 | 3/5 | 3/3 |
| nli-finetuned | labeled | 3/3 | 1/2 | 3/3 | 2/2 | 5/5 | 4/4 | - | - | 2/2 | 4/5 | 3/3 |
| nli-finetuned | e2e llm-v1 | 3/3 | 1/2 | 3/3 | 2/2 | 5/5 | 2/4 | - | - | 2/2 | 4/5 | 3/3 |
| hybrid (delivered) | labeled | 3/3 | 2/2 | 3/3 | 2/2 | 5/5 | 4/4 | - | - | 2/2 | 4/5 | 3/3 |
| hybrid (delivered) | e2e llm-v1 | 3/3 | 2/2 | 3/3 | 2/2 | 5/5 | 4/4 | - | - | 2/2 | 3/5 | 3/3 |

