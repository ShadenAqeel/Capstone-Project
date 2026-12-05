# Experiment log (Member 2)

One line per scored run, newest at the bottom. Numbers are copied from the result file. Counts go beside percentages.

| Date | Step | Label | Result file | Main numbers | What changed and why |
|---|---|---|---|---|---|
| 2026-12-05 | 2 | regex-v1 | dev_regex-v1_20261205-191900.json | detection P 0.8333 (100/120), R 1.0 (100/100), F1 0.9091; type, value, project 1.0 (100/100 matched); 20 spurious | First run. Optimistic: the rules and the templates were written by the same person, and one parser fix (a number before a full stop) followed a dry run on the development set. The 20 spurious claims are each report's closing line. |
| 2026-12-05 | 2 | llm-v1 | dev_llm-v1_20261205-192107.json | detection P 1.0 (100/100), R 1.0 (100/100), F1 1.0; type 1.0 (100/100), value 0.95 (95/100), project 1.0 (100/100); cost 0.011072 USD (_stats.json) | First run, prompt not tried before. All 5 value errors: the model copied a number without its currency or % sign, and the parser refuses a bare number. |
| 2026-12-05 | 2 | llm-v1.1 | dev_llm-v1.1_20261205-192139.json | detection P 1.0 (100/100), R 1.0 (100/100), F1 1.0; type, value, project 1.0 (100/100); value read from the sentence 5 times (_stats.json); answers from the llm-v1 cache, no new cost | One change: when value_text alone gives no value, the value is read from the sentence. Prompted by the 5 errors of llm-v1 on this set. |
| 2026-12-05 | 2 | regex-v2 | dev_regex-v2_20261205-192520.json (+ _by_wording.json) | detection P 0.8333 (100/120), R 1.0 (100/100); type 0.9 (90/100), value 0.9 (90/100), project 1.0 (100/100); seen wordings 63/63, dev-only wordings 27/37 | One change (step 2 review): rule words found only in dev-only templates removed (عاتق, ينتهي, في الاصل). All 10 errors are dev-only sentences (closing, closing_original, action_owner). regex-v1's 100/100 is therefore not a measure of unseen wording. |
| 2026-12-05 | 2 | llm-v1.2 | dev_llm-v1.2_20261205-192544.json | detection P 1.0 (100/100), R 1.0 (100/100); type, value, project 1.0 (100/100) | One change (step 2 review): without value words, numbers and dates are read outside «quoted names». No effect on this set: the 5 fallbacks are amounts and percentages. Answers from the cache. |
| 2026-12-05 | 2 | llm-v1.3 | dev_llm-v1.3_20261205-192702.json (+ _by_wording.json, _stats.json) | detection P 1.0 (100/100), R 1.0 (100/100); type, value, project 1.0 (100/100); seen wordings 63/63, dev-only wordings 37/37; cost 0.010273 USD | One change (step 2 review): few-shot examples no longer contain dev-only sentences, so the 37 dev-only claims are phrasing the model was not shown. Earlier llm-v1 rows showed it those wordings. |
| 2026-12-05 | 2 | llm-v1.4 | dev_llm-v1.4_20261205-192808.json (+ _by_wording.json, _stats.json) | detection P 1.0 (100/100), R 1.0 (100/100); type, value, project 1.0 (100/100); seen wordings 63/63, dev-only wordings 37/37; cost 0.009811 USD | One change (step 2 review): prompt line 'sentences about the report itself are not claims' removed, since it was written after regex-v1's 20 spurious closing lines. Still 0 spurious: the few-shot examples show that closing line left out. |

## Reading the step 2 extraction scores

- Project accuracy 1.0 in every row is built in: each development report names its project ID in its header. Whether the test reports do is open question 3.
- The precision gap (regex-v1/v2 0.8333 against llm-v1 1.0) comes entirely from one fixed closing line that every development report has; llm-v1 sees it left out in its examples. It says little about the test.
- action_owner values are perfect by construction: the owner appears in its English record form inside the Arabic sentence (4 claims).
- regex-v1 and llm-v1 to v1.2 saw the dev-only wordings (rules written next to the templates; examples showed them). regex-v2 and llm-v1.3 on do not: compare them on the dev-only slice (_by_wording.json): regex-v2 27/37, llm-v1.4 37/37.

## Metric changes

| Date | Change | Reason | Results re-run |
|---|---|---|---|
