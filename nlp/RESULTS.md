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

Not run yet. `nlp/scripts/final_test.sh`, on tag `m2-final-1`, runs each method once and counts it in
`nlp/results/TEST_RUNS.md`.

### Extraction (test)

_To be filled from the test result files._

### Verification, labeled claims (test)

_To be filled from the test result files._

### End to end (test)

_To be filled from the test result files._

### Number of test runs

_To be filled from `nlp/results/TEST_RUNS.md`._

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

