# Credit risk experiment history

## V11 · Adaptive probability calibration

[Calibration methods and V1–V11 comparison](docs/archive/CALIBRATION_V11.md) report prior-year selection, later-quarter reliability and portfolio outcomes. [Frozen V11 report](checkpoints/v11/CALIBRATION_V11.md).

## V10 · Validation and robustness

[Paired comparisons, calibration and drift](docs/archive/VALIDATION_V10.md) cover V1–V10 in the benchmark and separate later quarters. [Frozen V10 report](checkpoints/v10/VALIDATION_V10.md).

## V9 · Macroeconomic stress testing

[Historical and stressed V1–V9 portfolios](docs/archive/MACRO_V9.md) compare recession, interest-rate and stagflation assumptions. [Frozen V9 report](checkpoints/v9/MACRO_V9.md).

## V8 · Portfolio risk optimization

[Common funding budgets and V1–V8 results](docs/archive/PORTFOLIO_V8.md) compare profit, principal loss and tail risk. [Frozen V8 report](checkpoints/v8/PORTFOLIO_V8.md).

## V7 · Dynamic loss severity

[Expected loss and V1–V7 comparison](docs/archive/LOSS_V7.md) reports exposure, recovery, forecast error and simulated profit. [Frozen V7 report](checkpoints/v7/LOSS_V7.md).

## V6 · Competing risks

[Survival analysis and V1–V6 comparison](docs/archive/SURVIVAL_V6.md) reports payoff and payment cessation proxies, final charge-off performance and simulated profit. [Frozen V6 report](checkpoints/v6/SURVIVAL_V6.md).

## V5 · Profit-based approval

[Policy comparison](docs/archive/PROFIT_V5.md) evaluates V1–V4 scores using F1, profit cutoffs and rate-aware approval. V5 combines the V4 stack with rate-aware approval. [Frozen V5 report](checkpoints/v5/PROFIT_V5.md).

## V4 · Temporal ensembles

[CatBoost and stacking comparison](docs/archive/ENSEMBLE_V4.md) covers all four versions. The stack achieved .142124 mean Brier and the three-model average achieved .660656 mean AUC. [Frozen V4 report](checkpoints/v4/ENSEMBLE_V4.md).

## V3 · Temporal weighting

[Results and limitations](docs/archive/TEMPORAL_V3.md) compare training and calibration weights with V1 and V2. Combined weighting reduced average Brier score to .142312. [Frozen V3 report](checkpoints/v3/TEMPORAL_V3.md).

## V1 · Frozen reference

[Phase 1 results](checkpoints/v1/MATURITY_RESULTS.md) and [metrics](checkpoints/v1/artifacts/maturity_comparison.json) accompany the served artifacts, four research models, source files and dependency lockfile. The snapshot excludes borrower records. Verify with `(cd checkpoints/v1 && shasum -a 256 -c SHA256SUMS)`. The live API continues using its existing model. Treat checkpoint directories as append-only and give each new experiment a new version.

## V2 · Expanding-window benchmark

**Keep the blend for ranking experiments and shallow trees for probability estimation.** The blend improves AUC in four of five cohorts. Shallow trees improve Brier score in three. Both lose on 2013 five-year loans. No deployment change is warranted from this retrospective comparison alone.

Each row below averages five January–September issue cohorts equally. This gives a 6,367-loan cohort the same influence as a 194,357-loan cohort. Higher AUC and average precision are better. Lower Brier score and log loss are better.

| Method | AUC | Average precision | Brier | Log loss |
|---|---:|---:|---:|---:|
| V1 pooled mature recipe | .654805 | .282331 | .143499 | .451720 |
| Shallow weighted trees | .657093 | .287169 | **.142825** | .449775 |
| Shallow unweighted trees | .656778 | .287036 | .143685 | .452653 |
| Unweighted with beta calibration | .656778 | .287036 | .142876 | **.449701** |
| Equal blend of V1 and unweighted sigmoid | **.658393** | **.288168** | .143086 | .450786 |

### Where the changes helped

| Term | Issue year | Loans | V1 AUC | Blend AUC | V1 Brier | Shallow Brier |
|---|---:|---:|---:|---:|---:|---:|
| 36 | 2013 | 68,442 | .65914 | .66069 | .106305 | .106791 |
| 36 | 2014 | 112,550 | .66692 | .67254 | .111405 | .110815 |
| 36 | 2015 | 194,357 | .68722 | .69223 | .120485 | .119608 |
| 60 | 2012 | 6,367 | .63709 | .64395 | .197254 | .194169 |
| 60 | 2013 | 22,503 | .62366 | .62256 | .182044 | .182744 |

The 2012 five-year cohort accounts for most of the average Brier improvement. Calibration remains a concern. For example, shallow trees predict 13.20% against 14.92% observed in the 2015 three-year cohort.

### Methods and research

- [Lessmann et al., credit scoring benchmarks](https://www.sciencedirect.com/science/article/abs/pii/S0377221715004208) motivate comparing multiple classifiers and ensembles. Our blend averages two calibrated LightGBM probabilities. The shallow configuration changes several settings together, including 240 rounds, 15 leaves, depth 5, learning rate .035 and minimum leaf size 150. The test cannot isolate any one setting.
- [Instance sampling in credit scoring](https://www.sciencedirect.com/science/article/pii/S0169207011001403) motivates testing sensitivity to class balance. We held rows fixed and removed positive-class weighting. This hurt mean Brier score with sigmoid calibration.
- [Kull et al., beta calibration](https://proceedings.mlr.press/v54/kull17a) motivate using log(p) and −log(1−p) as calibration inputs. Our regularized logistic fit improved mean log loss over the same unweighted scores calibrated with a sigmoid.
- [Credit scoring with drift adaptation](https://link.springer.com/article/10.1007/s43069-022-00177-1) motivates monitoring changing performance. Next, compare recent-year weighting with expanding windows using a fresh evaluation period and report paired month-level uncertainty. These five cohorts have already informed model selection.

### Reproduction and limits

Run `python -m src.vintage_benchmark` from the project root. It checks the V1 manifest, uses the Phase 1 cache or rebuilds it from the raw archive, and writes [V2 metrics](artifacts/vintage_v2.json). The latest fold for each term must reproduce the V1 pooled metrics within 0.0000001. V2 saves metrics and code only. Models fit during evaluation are transient.

For test year Y, fit on mature resolved loans issued before Y−1, calibrate on Y−1, and test on the indicated term in Y. Both terms contribute to training where eligible. The maturity rule uses the March 2019 snapshot throughout. Some earlier outcomes would have been unknown at scoring time. Dated repayment histories or an observation gap are needed for a true historical deployment simulation. Folds share training data. These small gains are exploratory.
