# Credit risk research priorities

**First experiment — measure how incomplete follow-up changes the score.** The current model predicts a mix of charge-off, default and current serious delinquency among loans with selected statuses. Treating its output as the lifetime probability of charge-off for every new loan requires evidence the current evaluation does not provide.

## What the raw file shows

I grouped the accepted-loan archive by issue year and contractual term, counting rows before and after applying only the status mapping in [data_cleaning.py](src/data_cleaning.py). Each cell shows retained loans / issued loans. The periods follow [splits.py](src/splits.py).

| Issue year | Split | 36 months | 60 months |
|---|---|---:|---:|
| 2014 | Train | 162,570 / 162,570 (100%) | 60,867 / 73,059 (83.3%) |
| 2015 | Train | 283,087 / 283,173 (99.97%) | 93,818 / 137,922 (68.0%) |
| 2016 | Validation | 235,192 / 323,495 (72.7%) | 62,459 / 110,912 (56.3%) |
| 2017 | Test | 133,652 / 320,419 (41.7%) | 43,673 / 123,160 (35.5%) |
| 2018 | Test | 45,753 / 344,671 (13.3%) | 17,786 / 150,571 (11.8%) |

The test retains **240,864 of 938,821 loans (25.7%)**, matching the test count in [model_comparison.csv](artifacts/model_comparison.csv). Early payoffs and early distress can both appear while many regularly paying borrowers disappear. These counts establish selection but cannot tell us the direction of the error in default rates or AUC.

## Six papers and the experiments they motivate

### 1. Define the outcome and follow-up first

Li, Li, Bellotti and Yao, [The profitability of online loans](https://www.sciencedirect.com/science/article/abs/pii/S0377221722006567), use monthly LendingClub repayment information to model default and prepayment as competing events. Once a loan is paid off, it cannot subsequently default.

**With the current snapshot**, start with 36-month loans. Verify the observation cutoff, then select entire issue cohorts whose scheduled maturity plus a documented resolution period precedes that cutoff. Report residual unresolved statuses separately. Compare charge-off only with the current broader target on the same cohorts, showing how many cases change. For unresolved loans, show the range obtained by assigning all unresolved cases first to repayment and then to charge-off. Keep a separate 60-month analysis.

**With dated histories**, estimate default by month 12 with payoff as a competing event and active loans followed until their last observation. Verify event dates before building labels. Last payment alone cannot establish the date of default. At every historical scoring date, train only on outcomes already observable then. A split on origination date alone does not enforce this condition.

### 2. Check whether probabilities travel across years

Bequé et al. (2017), [Approaches for credit scorecard calibration](https://www.sciencedirect.com/science/article/pii/S0950705117303568), compare methods for converting scores into credit probabilities.

Use one frozen LightGBM model and identical loans for raw, sigmoid and isotonic scores. Fit calibration on an earlier period, choose the policy on a subsequent period and reserve the latest eligible period for evaluation. Report mean predicted versus observed risk, Brier score, log loss and reliability plots by term and issue year. Include counts per bin. The saved comparison mixes a 200,000-row fit with an 831,051-row pretrained model, so its Brier gap cannot isolate calibration.

### 3. Match loss severity to the event

Ke Li et al., [Predicting loss given default using post-default information](https://www.sciencedirect.com/science/article/pii/S0950705121003312), discuss the distinction between historical recovery information and what can be observed at scoring time.

The working copy estimates severity from charged-off loans while the classifier also counts late loans. Some late loans may cure. Pair charge-off probability with loss conditional on charge-off, or estimate losses across the entire broader event group. Keep recovery fields on the outcome side. Compare a constant severity with term-specific estimates using comparable recovery windows. Evaluate total predicted versus realized net principal loss by vintage, using original principal consistently as the exposure base.

### 4. Choose a threshold for a stated decision

Verbraken et al. (2014), [Development and application of consumer credit scoring models using profit-based classification measures](https://www.sciencedirect.com/science/article/abs/pii/S0377221714003105), explicitly value credit decisions in economic terms.

Compare the F1 cutoff against policies that account for performing-loan margin and charge-off loss. Under a simple two-outcome scenario, expected net value is (1 − p) × net gain on repayment − p × net loss on charge-off. Use dollar amounts over the same horizon. Vary funding cost and severity, then report approval share, defaults captured and net value per 1,000 historical funded loans. Label simulated economics clearly. Freeze the cutoff with its calibrated model before testing.

### 5. Test dependence on LendingClub underwriting

[Important factors determining Fintech loan default](https://www.sciencedirect.com/science/article/abs/pii/S0167268120300822) studies the same 2007–2018 platform and identifies associations with assigned credit quality and borrower characteristics.

Compare otherwise identical fits with and without platform grade, subgrade, interest rate and rate-derived installment features. Keep borrower credit information in both. This measures the value of platform pricing information and clarifies whether the model can run before a loan is priced. Report paired changes in AUC and Brier score on the same loans.

### 6. Bound claims about rejected applicants

Ehrhardt et al. (2021), [Reject inference methods in credit scoring](https://pubmed.ncbi.nlm.nih.gov/35707081/), explain why evaluating methods for rejected applicants depends on assumptions about missing outcomes.

Use the local rejected archive for a coverage audit. Compare only fields with equivalent definitions and dates, checking missingness first. Rejection is a lender decision, not an observed repayment outcome. Keep performance claims limited to funded loans unless independent repayment outcomes become available.

## Decision rule for the next model comparison

Publish cohort coverage and target definitions alongside the results. Compare candidates on identical training budgets and test rows, with paired uncertainty intervals resampling issue months where enough months exist. Prefer a change only if its benefit persists across eligible cohorts and plausible cost scenarios. If the snapshot cannot support a historically valid backtest, label the exercise retrospective and document the missing dates.
