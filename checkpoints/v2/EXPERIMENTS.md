# Credit risk experiment history

## V1 · Frozen reference

[Phase 1 results](../v1/MATURITY_RESULTS.md) and [metrics](../v1/artifacts/maturity_comparison.json) accompany the served artifacts, four research models, source files and dependency lockfile. The snapshot excludes borrower records. Verify with `(cd checkpoints/v1 && shasum -a 256 -c SHA256SUMS)`. The live API continues using its existing model. Treat checkpoint directories as append-only and give each new experiment a new version.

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
