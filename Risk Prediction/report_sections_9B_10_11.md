# 9-B. Technical Solution: Risk, Conflicts and What-if

> All numbers come from the Colab run on 6 Dec 2026 with the pretrained embeddings (`paraphrase-multilingual-MiniLM-L12-v2`).

## 9-B.1 Risk estimation (④ `predict_risk`)
**Question:** will the project's PDO or IP rating be lower in its next status report?

**Input:** one row per ISR from `data/reports.csv` (1,145 reports that have a next report).

**Features (14 numbers):**
- current ratings and their change from the previous report: PDO, IP and overall risk
- `time_elapsed_pct`, `pct_disbursed`, and the gap between them (time used minus money spent)
- closing-date extension in days, a flag for "was extended", log of the financing amount
- flags for a missing risk rating and for a missing narrative

**Text:** the "Key Issues" narrative, turned into a vector with a pretrained multilingual sentence-embedding model (`paraphrase-multilingual-MiniLM-L12-v2`). This is the transfer-learning part.

**Models:**

| Model | Role | Imbalance handling |
|---|---|---|
| Logistic regression | baseline | `class_weight="balanced"` |
| Gradient boosting | baseline | `class_weight="balanced"` |
| MLP (64, 16), numbers only | AI model, without text | oversampling of the positive class |
| MLP (64, 16), numbers + text | AI model from the plan | oversampling of the positive class |

Missing values are filled with the training median, and features are standardised. The model used by `predict_risk` is the one with the best validation AUC; the test set is not used to choose it.

**Output:** a probability and the top 3 factors. A factor's effect is how much the probability falls when that feature is set back to its typical (median) value.

## 9-B.2 Conflicts (⑤ `find_conflicts`)
**Dates:** the demo portfolio (32 tasks in 4 Jordanian projects) is a directed graph built with `networkx`.
- A forward pass sets each open task to start the day after its last predecessor finishes, across projects. Completed tasks keep their dates.
- The forward pass reproduces every planned date in the data, which checks the graph.
- The critical path is found by walking back from the project's last task to the predecessor that drives its start date.

The function reports three kinds of date problems:
- a dependency on another project
- a broken date: a task that now starts later than planned
- a project that finishes after its closing date (the latest revised closing date in its ISRs)

**Scope overlap:** every pair of tasks from different projects is compared by the cosine similarity of the embeddings of their names (English and Arabic together).
- The baseline is keyword match: the share of common words, ignoring generic words such as "plan" and "program".
- The generic "setup and PMU staffing" task is left out, because every project has its own.
- The top 5 pairs are shown for a person to check.

## 9-B.3 What-if (⑥ `what_if`)
A change can be:
- a delay to a task
- a new duration for a task (for example 2 months instead of 4)
- a new finish date for the project

The system then:
1. re-runs the schedule and finds the tasks and projects that move
2. recomputes the critical path and the days late against the deadline or closing date
3. re-runs the risk model. A delay that pushes a project past its closing date enters the model as the extension it would need (`closing_extended_days`). A new deadline from the sponsor also changes `time_elapsed_pct`.
4. writes recommendations: crashing, fast-tracking, cutting scope, or a formal extension request

The recommendations are written by Claude Haiku from the computed results only. A checker rejects the text if it contains any number that is not in the results, and fixed templates are used instead. The templates are also used when there is no API key.

---

# 10. Training and Evaluation

## 10.1 What is trained
Only the risk model (④) is trained. Conflicts (⑤) and what-if (⑥) are calculations on a graph, so they are checked with unit tests and by hand instead of metrics.

## 10.2 Risk model
**Target:** `rating_dropped_next`, taken for free from the next real ISR of the same project. It is positive for 16.9% of reports, so the data is imbalanced.

**Split by project** (70 / 15 / 15), so reports of the same project are never in two splits. Consecutive reports of one project are very similar, and a random split would leak them.

| Split | Reports | Rating dropped |
|---|---|---|
| Train | 821 | 136 |
| Validation | 135 | 21 |
| Test | 189 | 36 |

**Process:**
- Every model is trained on train only.
- The model and the decision threshold are chosen on validation. The threshold is the one with the best F1, because the default of 0.5 is not suitable for imbalanced data.
- The test set is used once, at the end.
- In the notebook, the course models (KNN, SVM, decision tree, random forest) are also compared with 5-fold `GroupKFold` cross-validation on train, grouped by project, because the validation set has only 21 positives.
- K for KNN (53) and the tree depth (3) are chosen by the same cross-validation.

**Metrics:**
- **ROC-AUC**, because it does not depend on the threshold, with a 95% bootstrap confidence interval (2,000 resamples)
- **F1** at the threshold chosen on validation
- **Recall**, because a missed project whose rating then drops is worse for a PMO than an extra review
- Accuracy is not used to compare models: always predicting "no drop" gives 84% accuracy on validation and finds no project.

## 10.3 Conflicts and what-if
**Scope overlap:** the demo data has 3 overlaps built in on purpose (A2–W3, A2–W7, G4–Y4). We measure how many of them appear in the top 5 of 294 cross-project pairs, for the AI method and for keyword match. The top 5 are also checked by hand in `results/conflicts_manual_check.csv`, and the result is compared with the built-in overlaps.

**Dates and what-if:** checked with tests in `tests/test_member3.py`:
- the forward pass reproduces the planned dates
- the Youth project ends 98 days after its closing date because of G3
- a 90-day delay to G3 moves Y8 by 90 days
- shortening Y8 by 60 days leaves the project 38 days late

---

# 11. Results

## 11.1 Risk (test set, 189 reports)

| Model | Val AUC | Test AUC | Test AUC 95% CI | Test F1 |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.702 | 0.661 | 0.568 – 0.754 | 0.365 |
| Gradient boosting (baseline) | 0.698 | 0.695 | 0.598 – 0.786 | 0.406 |
| MLP, numbers only | 0.770 | 0.649 | 0.552 – 0.737 | 0.263 |
| MLP, numbers + text (embeddings) | 0.636 | 0.671 | 0.580 – 0.761 | 0.421 |

Course models from the notebook, 5-fold cross-validation on train (grouped by project):

| Model | CV AUC (mean ± std) |
|---|---|
| Logistic regression | 0.700 ± 0.023 |
| Random forest | 0.693 ± 0.038 |
| Decision tree (depth 3) | 0.662 ± 0.046 |
| KNN (K = 53) | 0.653 ± 0.048 |
| SVM (RBF) | 0.652 ± 0.041 |

The same models on the test set (threshold chosen on validation):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random forest | 0.624 | 0.308 | 0.778 | 0.441 | 0.726 |
| SVM (RBF) | 0.698 | 0.338 | 0.611 | 0.436 | 0.685 |
| Decision tree (depth 3) | 0.709 | 0.327 | 0.500 | 0.396 | 0.678 |
| MLP, numbers + text | 0.709 | 0.339 | 0.556 | 0.421 | 0.671 |
| Logistic regression | 0.577 | 0.256 | 0.639 | 0.365 | 0.661 |
| MLP, numbers only | 0.704 | 0.250 | 0.278 | 0.263 | 0.649 |
| KNN (K = 53) | 0.714 | 0.295 | 0.361 | 0.325 | 0.639 |

**What the results show:**
- All models are better than chance but only moderate: test AUC is between 0.64 and 0.73.
- The best model on the test set is the random forest: AUC 0.726, and it finds 78% of the projects whose rating then drops (recall 0.778).
- The confidence intervals overlap, so no model is clearly better than the others on 189 test reports (36 positives).
- The pretrained text embeddings helped the MLP a little (test AUC 0.649 → 0.671, F1 0.263 → 0.421), but the neural network did not beat the simpler models. With about 800 training reports, a random forest on the numbers is enough; the text gives a small extra signal.
- The model chosen on validation (MLP on numbers only) was the weakest on test. The validation set is small (21 positives), so choosing by validation alone is unstable. Cross-validation on train ranked logistic regression and random forest first, which matches the test results better.
- For the 4 demo projects, the top factors were mostly the current IP rating and the share of time elapsed. Projects rated Satisfactory have more room to drop than projects already rated low.

**Sample output** (`predict_risk("P170669")`, Youth, Technology and Jobs, report of 13 Feb 2025): probability 0.195, not high risk; top factor: the closing date was extended.

## 11.2 Conflicts
`find_conflicts("P170669")` finds:
- **Dependency:** Y4 (Youth) cannot start before G3 (Digital Government) finishes on 2025-09-24.
- **Beyond closing:** Youth's last task finishes 2027-06-06, but its closing date is 2027-02-28: **98 days over**. The critical path runs G1 > G3 > Y4 > Y6 > Y8, through the other project.
- **Scope overlap:** "Digitizing government-to-person services" (Y4) and "Digitizing priority government services" (G4), similarity 0.864.

| Method | Designed overlaps in top 5 | Precision@5 | Recall@5 |
|---|---|---|---|
| Similarity with embeddings (AI) | 2 / 3 | 0.40 | 0.67 |
| Keyword match (baseline) | 1 / 3 | 0.20 | 0.33 |

Top 5 pairs found by the AI method, checked by hand (`results/conflicts_manual_check.csv`):

| Pair | Similarity | Real overlap? |
|---|---|---|
| G4 Digitizing priority government services / Y4 Digitizing government-to-person services | 0.864 | Yes |
| G8 Social impact assessments / Y8 Impact evaluation | 0.801 | No: safeguards study vs programme evaluation |
| G3 Unified government e-services platform / Y4 Digitizing government-to-person services | 0.733 | No: already a dependency, not duplicate work |
| A6 Launch of reimbursable grant facility / Y5 Startup grants | 0.723 | Partly: two grant schemes for different beneficiaries, worth coordinating |
| A2 National rainwater harvesting plan / W3 Annual intersectoral water allocation plan | 0.655 | Yes |

- The embeddings found twice as many of the built-in overlaps as keyword match (2 of 3 against 1 of 3).
- They found A2–W3, two water-planning tasks whose names share meaning but no words, which keyword match cannot see.
- They missed A2–W7 (drought contingency plans), which is outside the top 5.
- Keyword match ranked pairs only by shared words such as "digital" and "government", so its top 5 is mostly the Digital Government and Youth projects.
- Two of the five pairs are false alarms. The tool is useful to point a person at likely overlaps, not to decide alone, which is why the plan keeps a human check.

## 11.3 What-if scenarios

Risk before and after are computed under the same assumption: the closing date is moved to cover the schedule, or set to the sponsor's deadline in the last scenario. Only the change itself differs between the two numbers. The risk from the last report as it is (0.195 for Youth) is not used as "before", because it does not include the schedule that already runs past the closing date.

| Scenario | Project | Finish before → after | Days late | Risk before → after |
|---|---|---|---|---|
| G3 is 90 days late | Youth (P170669) | 2027-06-06 → 2027-09-04 | 188 | 0.174 → 0.156 |
| G3 is 90 days late | Digital Gov. (P180291) | 2026-12-18 → 2027-03-18 | on time (470 days early) | 0.027 → 0.027 |
| Y8 in 2 months instead of 4 | Youth | 2027-06-06 → 2027-04-07 | 38 | 0.174 → 0.187 |
| Finish by the closing date | Youth | 2027-06-06 | 98 | 0.174 → 0.195 |

- A 3-month delay in another project's platform (G3) almost doubles Youth's overrun, from 98 to 188 days, while Digital Government itself stays on time.
- Doing the impact evaluation in 2 months instead of 4 is not enough: the project is still 38 days late. The recommendations are to crash or fast-track Y4 after G3, review the scope of Y8, or request a 38-day extension.
- The risk model changes very little in these scenarios. It reads report-level numbers, and a schedule change reaches it only through the extension days and the share of time elapsed. Schedule risk is therefore shown mainly in days late, not in the probability.
- The direction can look odd. Youth is already extended by 699 days. For projects with an extension that long, the model gives a slightly lower probability when the extension grows (0.33 at 100 days, 0.27 at 400 days of extension for this project). So a longer delay shows a small drop (0.174 → 0.156), and a shorter task or holding the closing date shows a small rise. This is a pattern the model learned from the reports, not an effect of the schedule, so we read these probabilities as weak signals and rely on days late for the decision.
- In an earlier version, "before" was the risk from the last report and "after" assumed the closing date was extended. The two numbers were not comparable, and a team member caught it while connecting the code to the website. Both now use the same assumption.

---

# Notes for sections 5 and 6 (my part)
**Objectives:**
- predict whether a project's rating will drop in the next report, and compare a neural network with text embeddings against logistic regression and gradient boosting (ROC-AUC, F1)
- detect date conflicts and scope overlaps between projects, compared with keyword matching
- answer "what if" questions with the affected tasks, projects, risk and recommendations

**In scope:** the 4-project demo portfolio for conflicts and what-if; World Bank ISRs from Jordan, Egypt and Morocco for risk.

**Out of scope:** real task progress (the demo tasks are planned, not actual), resource levelling and cost in the what-if, and probability calibration.
