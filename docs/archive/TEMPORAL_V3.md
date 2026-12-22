# V3 · Temporal weighting and calibration

**Use combined weighting as the next probability benchmark.** It lowered Brier score against V2 shallow trees in all five matched cohorts. Its AUC lead over the V2 blend was only 0.000029, with wins in two of five cohorts. Keep the blend as a ranking comparator. No deployed model changed.

## Equal-weight averages across five cohorts

| Recipe | AUC ↑ | Average precision ↑ | Brier ↓ | Log loss ↓ | Mean absolute cohort rate error ↓ |
|---|---:|---:|---:|---:|---:|
| V1 pooled mature | .654805 | .282331 | .143499 | .451720 | 2.32 pp |
| V2 shallow | .657093 | .287169 | .142825 | .449775 | 2.00 pp |
| V2 blend | .658393 | .288168 | .143086 | .450786 | 2.26 pp |
| V2 beta | .656778 | .287036 | .142876 | .449701 | 2.00 pp |
| V3 training weights | .658422 | .288902 | .142459 | .448879 | 1.77 pp |
| V3 calibration weights | .657093 | .287169 | .142622 | .449252 | 1.69 pp |
| **V3 combined** | **.658422** | **.288902** | **.142312** | **.448499** | **1.48 pp** |

Rate error is the absolute difference between mean predicted and observed charge-off rates in percentage points, averaged across cohorts. It does not establish calibration within risk bands.

## Where the gain came from

| Term | Issue year | Loans | V1 Brier | V2 shallow Brier | V3 combined Brier | V2 blend AUC | V3 combined AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 36 | 2013 | 68,442 | .106305 | .106791 | .106350 | .660689 | .660093 |
| 36 | 2014 | 112,550 | .111405 | .110815 | .110681 | .672543 | .675407 |
| 36 | 2015 | 194,357 | .120485 | .119608 | .119504 | .692226 | .695659 |
| 60 | 2012 | 6,367 | .197254 | .194169 | .192324 | .643948 | .642337 |
| 60 | 2013 | 22,503 | .182044 | .182744 | .182700 | .622561 | .618613 |

The smallest cohort supplies about 72% of the average Brier reduction versus V2 shallow. Excluding it leaves a reduction of about .000181. V1 still beats combined weighting on Brier in both 2013 cohorts. For the separate earlier 2012 three-year check (28,289 loans), combined weighting scored .657933 AUC and .116159 Brier, versus .656525 and .116159 for the V2 blend. This earlier check is excluded from all averages.

## Design and limits

Use the V2 shallow model, retaining class weights and training-only preprocessing. Weight training loans by issue month with a 12-month half-life and calibrate the sigmoid with a 6-month half-life. Normalize weights separately to mean one. These fixed choices test gradual adaptation to drift. No test outcomes update the model. V1 here means the pooled mature recipe, not the served artifact.

For each January–September test year, train through two years earlier and calibrate on the prior year. The benchmark verifies both old manifests and reproduces V1, shallow, unweighted and blend scores within 0.0000001. V2 beta metrics are read from the checkpoint. The March 2019 maturity filter still allows earlier loans whose eventual outcomes were unknown at historical scoring time. No fresh later cohort was available.

A paired bootstrap of 10,000 month resamples gives a descriptive 95% range of −.000648 to −.000385 for combined minus shallow Brier. Resampling matches terms in the same calendar year and holds trained models fixed. With nine months per cohort it cannot measure uncertainty across future years, serial dependence or retraining. Validate on later dated repayment histories before deployment.

## Reproduce

From the project root run `python -m src.temporal_v3` then `python -m src.temporal_summary`. See [fold and monthly results](../../artifacts/temporal_v3.json) and [summary with intervals](../../artifacts/temporal_v3_summary.csv). The V3 checkpoint preserves code, test source, results and this report. Training models are transient. Verify from the project root with `(cd checkpoints/v3 && shasum -a 256 -c SHA256SUMS)`.
