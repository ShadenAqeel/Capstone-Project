# Member 3: Risk Prediction (④ risk, ⑤ conflicts, ⑥ what-if)

## How to run
```bash
pip install -r requirements.txt
python risk.py train        # trains and evaluates the risk models, saves models/risk_model.joblib
python conflicts.py         # conflicts for the 4 demo projects + scope-overlap evaluation
python what_if.py           # what-if scenarios
python results_tables.py    # results tables for report section 11: results/member3_tables.md
python -m pytest tests/test_member3.py
```
The model file is not pushed because it depends on the scikit-learn version. If it is missing, the first call to `predict_risk` trains it (a few seconds).

The notebook `Risk Prediction.ipynb` runs the same work step by step in Colab, following the Unit 4 lectures.

## Functions (for Member 4)
```python
from risk import predict_risk          # predict_risk("P167946") -> {probability, top_factors, ...}
from conflicts import find_conflicts   # find_conflicts("P170669") -> [{other_project, type, detail, owner}, ...]
from what_if import what_if            # what_if("P170669", {"task": "Y8", "duration_days": 60})
                                       #   -> {affected, new_risk, recommendations, projects, ...}
```
Changes accepted by `what_if`:
- `{"task": "G3", "delay_days": 90}`: a task finishes 90 days late
- `{"task": "Y8", "duration_days": 60}`: a task takes 60 days instead of its plan (2 months instead of 4)
- `{"finish_by": "2027-02-28"}`: the sponsor wants the project finished by this date

## What each part does
- **④ Risk:** will the project's rating drop in the next report? Trained on `reports.csv` (target `rating_dropped_next`) with the split by project. Baselines: logistic regression and gradient boosting. AI model: an MLP on the numbers + text embeddings. The model used is the one with the best val AUC; test is not used to choose it.
- **⑤ Conflicts:** a dependency graph (networkx) over `demo_portfolio.csv`. It finds dependencies on another project, dates that break after a change, and a project that finishes after its closing date. Scope overlap is measured by the similarity of task names (English + Arabic), compared with keyword match.
- **⑥ What-if:** re-runs the schedule and the critical path, finds the affected tasks and projects, re-runs the risk model and gives recommendations. The recommendations are written by Claude Haiku from the computed results only, and a checker rejects any number that is not in the results. Without an API key, or if the text is rejected, fixed templates are used.

## Notes for the report
- **Text:** the results in `results/` come from the Colab run with the pretrained embeddings. If `sentence-transformers` is not installed, the code falls back to TF-IDF and writes this in the result files.
- **Probabilities:** the MLP is trained on balanced data, so its probability is good for comparing projects, not as an exact percentage.
- **Risk in what-if:** the risk model reads report-level numbers only, so a schedule change reaches it only through the extension days and the share of time used. Its change is small and can go either way.
- **Before and after:** both move the closing date to the end of the schedule, so the only difference is the change. `risk_reported` is the last report as it is. Compare `risk_before` with `risk_after`.
- **Scope overlap:** measured on the 3 overlaps built into the demo data, and the top pairs are checked by hand (`results/conflicts_manual_check.csv`), as the plan says. The generic "setup and PMU staffing" tasks are left out because every project has its own.
- **API key:** goes in a `.env` file (`ANTHROPIC_API_KEY=...`), which is not pushed to git.
