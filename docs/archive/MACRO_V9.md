# V9 · Macroeconomic stress testing

**Keep V8 as the reference portfolio.** V9 gained $150,352 in historical simulated profit (+0.18%) and reduced observed principal loss by $4.09M at approximately $2.695B of funding. It won only 19 of 45 monthly term groups and two of five cohorts. The 2015 three-year cohort added $586,575 while the other four together lost $436,223 relative to V8. The small aggregate improvement does not establish a durable advantage.

## Same budgets, fixed portfolios

Simulated cumulative profit in USD millions across 404,219 previously funded loans. Each version allocates up to half the monthly principal within term. Base results replay all 360 V1–V8 term-month records for funding, counts, charge-offs, principal losses, expected losses and profit within one cent. Stress cases hold selections fixed.

| Version | Base | Recession | Recession with stronger jobs effect | Rate shock | Stagflation |
|---|---:|---:|---:|---:|---:|
| V1 pooled | 76.86 | 74.14 | 21.99 | −10.36 | −24.09 |
| V2 blend | 80.12 | 77.67 | 27.02 | −6.75 | −20.02 |
| V3 temporal | 82.71 | 80.41 | 30.50 | −3.97 | −17.00 |
| V4 lowest probability | 53.00 | 53.23 | 20.53 | −30.86 | −39.17 |
| V5 rate-aware stack | 83.55 | 81.27 | 31.58 | −3.08 | −16.05 |
| V6 competing risks | 82.85 | 80.47 | 30.14 | −4.33 | −17.50 |
| V7 loan-level severity | 84.63 | 82.34 | 32.97 | −2.05 | −14.99 |
| V8 tail penalty | 85.76 | 83.85 | 36.75 | −0.47 | −12.74 |
| V9 macro penalty | 85.91 | 84.13 | 37.80 | −0.15 | −12.19 |

V9 selected 189,519 loans with a 13.35% charge-off share. Observed principal loss was $194.61M versus $167.94M expected. Using V8's common 20,000-shock simulation, base 95% CVaR fell from $465.14M to $458.42M. This is a separate base risk measure. The scenario columns are deterministic sensitivity estimates.

## Scenario assumptions

Changes are percentage points relative to lagged conditions at origination. These are custom scenarios.

| Case | Unemployment | CPI inflation | Real GDP growth | Effective funds rate |
|---|---:|---:|---:|---:|
| Recession | +3 | −1 | −4 | −1 |
| Rate shock | 0 | +2 | 0 | +2 |
| Stagflation | +2 | +3 | −2 | +2 |

The model estimated zero direct unemployment sensitivity for charge-off probability in all folds under the imposed nonnegative constraint. Only one severity model gave it positive weight. The stronger jobs case replaces the probability coefficient with an assumed 10% increase in odds per percentage point of unemployment, after choosing loans. The $46.33M change in V9 recession profit is a warning about model uncertainty. A mild fitted recession response offers little assurance.

V9 keeps V8's ranking and subtracts 25% of the largest nonnegative incremental scenario cost per dollar. The cost combines stressed expected principal loss and funding changes using scheduled amortization. The rate change passes through one-for-one to V5's 5% funding assumption, with cuts limited by a zero effective funds rate floor. For retrospective profit, deduct credit loss changes and funding changes using historical dollar-years. The V9 rate shock adds $10.78M credit cost and $75.28M funding cost. Future changes in payment timing, income and collections are not modeled.

## Data and estimation

The [lagged panel](../../artifacts/macro_v9_inputs.csv) covers June 2007–September 2015. FRED sources are the Bureau of Labor Statistics [unemployment rate](https://fred.stlouisfed.org/series/UNRATE) and [consumer price index](https://fred.stlouisfed.org/series/CPIAUCSL), the Federal Reserve [effective funds rate](https://fred.stlouisfed.org/series/FEDFUNDS), and the Bureau of Economic Analysis [real GDP](https://fred.stlouisfed.org/series/GDPC1). Monthly series lag two months. Quarterly GDP lags five months from quarter start. CPI and GDP use year-over-year percentage growth. These are revised observations.

For each test year, use mature training loans through two issue years earlier. Estimate separate monthly log-odds deviations for charge-off rate and net principal severity on charge-offs relative to grade and term mix. Smooth with 20 average loan equivalents. Fit sign-constrained ridge regressions with penalty 50 and square-root monthly exposure weights. Unemployment and inflation effects are constrained nonnegative, growth nonpositive. The funds rate enters through financing cost. Each equation has only 43–79 issue months. These associations across origination cohorts are proxies for stress, with no causal identification or later independent recession validation. Historical outcomes may have been unresolved at scoring time. The same V4 probabilities and V7 severity forecasts are used for all portfolios.

## Reproduction

With the V7 local caches and frozen input panel, run `python3 -m src.macro_v9` then `python3 -m pytest -q`. For optional panel reconstruction, src/macro_data.py reads the FRED data tables UNRATE.txt and CPIAUCSL.txt and graph CSV files FEDFUNDS.csv and GDPC1.csv under data/interim/v9. Later releases can revise observations. The checkpoint includes the panel, code, test source, dependency specifications, aggregate results and report. No borrower records are archived. Verify with `(cd checkpoints/v9 && shasum -a 256 -c SHA256SUMS)`.

[Version comparison](../../artifacts/macro_v9_summary.csv) · [Scenario accounting](../../artifacts/macro_v9_scenarios.csv) · [Monthly results](../../artifacts/macro_v9_monthly.csv) · [Fitted sensitivities](../../artifacts/macro_v9_coefficients.csv)
