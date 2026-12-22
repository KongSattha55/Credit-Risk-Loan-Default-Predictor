# V4 · CatBoost, averaging and temporal stacking

**Use stacking as the next probability benchmark.** It has the best average precision, Brier score and log loss. The equal three-model average has the best mean ROC-AUC and improves ranking over V3 in every matched cohort. V3 still tracks cohort-level charge-off rates more closely. Production remains unchanged.

## Five matched cohorts

Each cohort has equal influence except in the last column, where every loan has equal weight. Lower Brier and log loss are better.

| Recipe | ROC-AUC | Average precision | Brier | Log loss | Loan-weighted Brier |
|---|---:|---:|---:|---:|---:|
| V1 mature pooled | .654805 | .282331 | .143499 | .451720 | .120192 |
| V2 shallow | .657093 | .287169 | .142825 | .449775 | .119679 |
| V2 blend | .658393 | .288168 | .143086 | .450786 | .119910 |
| V2 beta | .656778 | .287036 | .142876 | .449701 | .119641 |
| V3 combined | .658422 | .288902 | .142312 | .448499 | .119485 |
| V4 CatBoost | .658711 | .288471 | .142427 | .448692 | .119583 |
| V4 logistic | .653832 | .284915 | .143890 | .453716 | .120864 |
| V4 tree average | .659927 | .290400 | .142210 | .448118 | .119454 |
| V4 three-model average | **.660656** | .290803 | .142268 | .448425 | .119564 |
| V4 stack | .660497 | **.291130** | **.142124** | **.447907** | **.119434** |

## Where the stack helped

| Term | Issue year | Loans | V3 AUC | Stack AUC | V3 Brier | Stack Brier |
|---|---:|---:|---:|---:|---:|---:|
| 36 | 2013 | 68,442 | .660093 | .662180 | .106350 | .106239 |
| 36 | 2014 | 112,550 | .675407 | .677324 | .110681 | .110580 |
| 36 | 2015 | 194,357 | .695659 | .695504 | .119504 | .119511 |
| 60 | 2012 | 6,367 | .642337 | .647676 | .192324 | .191480 |
| 60 | 2013 | 22,503 | .618613 | .619803 | .182700 | .182811 |

The 2012 five-year cohort accounts for about 90% of the net equal-cohort Brier improvement. The stack improves Brier in three cohorts and slightly worsens it in both latest cohorts. Mean absolute error between predicted and observed cohort rates rises from 1.48 to 1.57 percentage points. The separate 2012 three-year check (28,289 loans) yielded .660757 AUC and .115981 Brier for stacking versus .657933 and .116159 for V3. It is excluded from averages.

## How the comparison works

- Reproduce V3 combined within 0.0000001 on each fold. Read V1 and V2 metrics from the verified V3 history. V1 means the pooled mature recipe. No current API scores enter this comparison.
- Use the same 98 engineered features and 12-month training half-life for V3 LightGBM, CatBoost (240 rounds, depth 5, learning rate .035, inherited positive class weight) and standardized logistic regression. CatBoost uses numeric inputs throughout. Scaling uses training rows only.
- Fit each base model through year Y−2. Use Y−1 predictions to fit separate sigmoid calibrators and, independently, a logistic stack on three raw probabilities. Both use a six-month half-life. Average calibrated probabilities equally for the two-tree and three-model alternatives. Score January–September of Y only after fitting.
- A 10,000-draw paired month bootstrap gives a descriptive 95% range of −.000288 to −.000088 for stack minus V3 Brier with equal cohort weighting. It holds models fixed and shares month draws for cohorts in the same year. It cannot measure future-year or retraining uncertainty.
- These are reused retrospective cohorts. March 2019 status data can include outcomes unavailable at historical scoring time. A later evaluation with dated outcome histories is needed before deployment.

## Reproduction

Use the existing project environment with CatBoost 1.2.10 added (see requirements-v4.txt). In this workspace run `PYTHONPATH=.venv/cb-only python3 -m src.ensemble_v4` followed by `python3 -m src.ensemble_summary`. The code requires the earlier checkpoint directories and Phase 1 cache or accepted archive. Run `python3 -m pytest -q` for tests.

[Fold scores, coefficients and monthly Brier scores](../../artifacts/ensemble_v4.json) · [Summary CSV](../../artifacts/ensemble_v4_summary.csv)

V4 archives experiment code, test source, dependency specification, metrics and report. The fitted models are transient. Verify with `(cd checkpoints/v4 && shasum -a 256 -c SHA256SUMS)`.
