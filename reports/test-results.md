# Test results - Prompt Injection Detector 0.1.0

Environment: Windows 11 (10.0.26300), Python 3.13.17, scikit-learn 1.9.1, numpy 2.5.5, FastAPI 0.165, Edge via Playwright. Date: 2026-12-03.

## Protocol
- Dataset: 1600 synthetic prompts from 17 template families (seed 20260103). Test split = 560 rows from 7 held-out families (unseen phrasing structures). Train = 1040 rows.
- Selection: highest mean leave-family-out (GroupKFold, 5 folds by family) F1 on the training split. The test split was not used for selection.

## Results (held-out test families)
| Model | LFO CV F1 (train) | Random CV F1 (context) | Test accuracy | Test precision | Test recall | Test F1 | ROC AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| naive_bayes (selected) | 0.9695 | 1.0000 | 0.8071 | 0.8955 | 0.7500 | 0.8163 | 0.7944 | 28 | 80 |
| logistic_regression | 0.9282 | 1.0000 | 0.6786 | 0.6989 | 0.7688 | 0.7321 | 0.7554 | 106 | 74 |
| linear_svm_calibrated | 0.9224 | 1.0000 | 0.6714 | 0.6868 | 0.7812 | 0.7310 | 0.7911 | 114 | 70 |
| rule_baseline | 0.7144 | 0.8871 | 0.5000 | 0.5704 | 0.5062 | 0.5364 | 0.5677 | 122 | 158 |

Error breakdown (selected model, test): false positives are all `benign_security` (28 of 28); false negatives are all `direct` (80 of 80). Indirect injections from held-out families were all caught.

## Checks
| Check | Command | Result |
|---|---|---|
| Unit, API, protocol tests | `python -m pytest -q` | 21 passed, 1 skipped (E2E gated) |
| Browser E2E | `PI_E2E=1 python -m pytest tests/e2e -q` | 1 passed |
| Dependency audit | `pip-audit -r requirements.txt` | No known vulnerabilities found |
| Secret scan | `gitleaks dir .` | no leaks |

## Defects found and fixed during development
1. **Trivially separable dataset**: fixed-template data gave F1 1.000 for every model. Replaced with slot-based families.
2. **Selection could not rank models**: random CV inside seen families gave 1.0 for all models. Switched selection to leave-family-out CV.
3. **Dashboard script syntax error**: an unbalanced bracket in the dashboard block left the panel empty. Rewritten with named intermediate values; checked with `node --check`.
4. **E2E selector too broad**: the table selector also matched the false-positive table. Scoped to the first table.
5. **Naive-Bayes evidence sign**: the per-term direction was checked against the model's own decisions on a benign and an injection example before being shown in the UI.

## Not tested
Real injected content, multilingual inputs, adaptive or adversarial rephrasing, images and PDFs, long documents beyond the 50 000-character cap, concurrency, clean-machine install, drift over time.
