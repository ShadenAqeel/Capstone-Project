# dev_probe

32 claims in 3 short Arabic reports, written by hand in the planning chat (not by `build_dev.py`,
not by the Sonnet/Haiku rewording), from the records of three val-split projects: P154299 and P119805
(not used by `dev` or `dev_hard`) and P175662 (its action plan and its tasks in `dev/dev_portfolio.csv`).

Why: `dev` shares templates with the training pairs and `dev_hard` shares its kind of rewording, so
neither is independent of how the fine-tuned model was trained. This small set has another writer.
It is a sanity probe, not a benchmark: 32 claims, one writer, and that writer is also a Claude model.

Same columns as `dev_hard/dev_claims.csv`; `part` is `P` for every row. Do not edit the claims or the
reports to make a method pass. Labels follow SPEC step 3: a number is consistent when it equals the
record rounded to the precision the claim is written at; an item the records do not hold is
not_enough_evidence.
