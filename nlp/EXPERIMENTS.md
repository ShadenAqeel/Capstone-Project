# Experiment log (Member 2)

One line per scored run, newest at the bottom. Numbers are copied from the result file. Counts go beside percentages.

| Date | Step | Label | Result file | Main numbers | What changed and why |
|---|---|---|---|---|---|
| 2026-12-05 | 2 | regex-v1 | dev_regex-v1_20261205-191900.json | detection P 0.8333 (100/120), R 1.0 (100/100), F1 0.9091; type, value, project 1.0 (100/100 matched); 20 spurious | First run. Optimistic: the rules and the templates were written by the same person, and one parser fix (a number before a full stop) followed a dry run on the development set. The 20 spurious claims are each report's closing line. |

## Metric changes

| Date | Change | Reason | Results re-run |
|---|---|---|---|
