# Approval cutoff by profit

> **Update after the [retrain](RETRAIN.md).** The new model's cutoffs are **0.19 for 36 months and 0.33 for 60 months**. The rest of this page explains the method using the previous model (0.24 and 0.40).
>
> | Loans issued 2013–2015, 5% funding | Previous model | New model |
> |---|---:|---:|
> | Estimated profit | $170.3M | **$213.1M** |
> | 36-month loans | $48.6M | $73.1M |
> | 60-month loans | $121.7M | $140.0M |
> | Amount lent | $9.0B | $8.7B |
> | Loans approved | 77% | 72% |
>
> The best cutoffs at 5% were 0.20 and 0.35. The served ones give up under 0.5% of that profit and do better if funding costs 6% or servicing costs 2%. At 6% funding the new cutoffs still earn $76M; at 7% they lose $62M. 36-month loans issued in 2015 still lose $1.3M.

**The 3-year cutoff stays at 0.24 and the 5-year cutoff rises from 0.24 to 0.40.** On loans issued 2013–2015, at a 5% funding cost, this raises estimated profit from $95M to $170M. The API and dashboard use these cutoffs.

| Loans issued 2013–2015 | Before (0.24 for all) | Now (0.24 / 0.40) |
|---|---:|---:|
| Estimated profit | $95.1M | **$170.3M** |
| Amount lent | $7.0B | $9.0B |
| Loans approved | 65% | 77% |
| 3-year loans: profit | $48.6M | $48.6M |
| 5-year loans: approved | 24% | 63% |
| 5-year loans: profit | $46.5M | **$121.7M** |

## Why one cutoff does not work

Five-year borrowers paid higher interest rates. At the same predicted risk they earned the lender more, so they can carry a higher cutoff. The old cutoff was chosen for F1, which ignores interest. It turned away three in four 5-year loans, most of which made money.

The extra 5-year loans are riskier: 28.8% of those that have finished were charged off. Interest covered the losses.

## How profit is measured

Payments received less a 1% servicing fee, collection fees, the amount lent, and the cost of funding the balance while it was outstanding. All cash figures come from the LendingClub file. Loans that had not finished by the snapshot are kept, assuming 90% of the remaining balance is repaid on current loans and 10% on late ones, with no further interest.

## Funding cost matters most

Best cutoff if chosen purely for profit on 2013–2015 loans:

| Funding cost | 3-year | 5-year | Profit, before | Profit, now |
|---:|---:|---:|---:|---:|
| 3% | 0.32 | 0.52 | $298M | $450M |
| 4% | 0.27 | 0.50 | $197M | $310M |
| **5%** | **0.22** | **0.45** | **$95M** | **$170M** |
| 6% | approve none | 0.39 | -$7M | $30M |
| 7% | approve none | 0.32 | -$108M | -$110M |

5% is an assumption, not a figure from the data. At 6% or more, 3-year loans lose money at any cutoff and pricing is the problem, not the cutoff.

**Why 0.40 and not 0.45 for 5-year loans:** it gives up about 4% of the profit in the base case, but does better if only 70% of the unfinished balance is repaid, if servicing costs 2%, or if funding costs 6%.

## Limits

- **Newer loans were worse.** At the new cutoffs, 5-year loans earned $42M in 2013, $58M in 2014 and $21M in 2015, although 2015 was the largest year. The added 5-year loans issued in November and December 2015 lost money. Three-year loans from 2015 lose $13M at the 0.24 cutoff.
- **Cutoffs chosen on past years did not carry over well.** Choosing on 2012–2014 and applying to 2015 gives a loss for both terms. Review the cutoffs regularly.
- **Not finished:** 17% of 2014 and 33% of 2015 five-year loans were still open.
- **The model has seen these loans.** Its AUC on 2015 three-year loans is 0.701, against 0.687 for the same recipe trained only on earlier loans. The 5-year gain comes mainly from approving more loans, so it depends little on this.
- Only loans LendingClub approved are covered. Profit is not discounted, and origination fees and overheads are excluded.

## A better rule to try next

A rule that also looks at the interest rate, approving when predicted profit is positive, turned the 2015 three-year result from a $13M loss into a $13M profit using only earlier years to fit it. It approved 41% of those loans instead of 83%. For 5-year loans it was not consistently better.

## Effect on the 2017+ test set

Recall falls from 69.4% to 57.4%, and flagged loans from 48.0% to 38.5%. That is the intended trade: more defaults are accepted because interest pays for them. These loans are too recent to measure profit.

## Change the cutoffs

Edit `PROPOSED` in `src/profit_cutoff.py`, then run `python -m src.profit_cutoff` and `python src/serving.py`. After a retrain, the bundle falls back to one max-F1 threshold until `PROPOSED_FOR` is updated for the new model.

## Reproduce

`python -m src.profit_cutoff --funding-cost 0.05` needs the raw LendingClub file and `data/interim/loans_features.parquet`. It checks that its scores match the served model and writes [all results](artifacts/profit_cutoff.json).
