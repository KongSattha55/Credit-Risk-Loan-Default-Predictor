# Retraining the served model

**The new model replaces the old one.** It ranks loans better, uses the right loans for training, and treats missing inputs the same way in training and serving. With its new cutoffs, simulated profit on 2013–2015 loans rises from $170M to $213M at a 5% funding cost.

## Results

Fairest test: refit each recipe on earlier loans and score finished loans it never saw.

| Term | Issued | Loans | Old AUC | New AUC | Old Brier | New Brier |
|---|---:|---:|---:|---:|---:|---:|
| 36 | 2013 | 68,442 | .6591 | .6597 | **.10631** | .10637 |
| 36 | 2014 | 112,550 | .6669 | **.6752** | .11140 | **.11069** |
| 36 | 2015 | 194,357 | .6872 | **.6966** | .12048 | **.11931** |
| 60 | 2012 | 6,367 | .6371 | **.6460** | .19725 | **.19204** |
| 60 | 2013 | 22,503 | **.6237** | .6181 | **.18204** | .18276 |
| **Average** | | | .6548 | **.6591** | .14350 | **.14223** |

The new recipe loses slightly on both 2013 groups. Two other recipes were close: without class weights, AUC was .0001 higher but Brier was worse.

On 2017+ loans, which neither model trained on:

| | Old model | New model |
|---|---:|---:|
| AUC | .7011 | **.7062** |
| Average precision | .4350 | **.4418** |
| Brier | **.1754** | .1828 |

**The worse Brier score here is expected.** This group only contains loans that defaulted or were repaid early, so 26% defaulted. The old model was calibrated on a similarly skewed group. The new one is calibrated on finished loans, where about 15% default, which is closer to a normal book.

### Later loans the served model never saw

These loans were issued just after the model's training and calibration loans of the same term. They had 3 to 5 months to settle after their term ended, not the usual 6. Of 100,699 loans, 151 had no final outcome and are excluded.

| Term | Issued | Loans | AUC | Brier | Predicted | Observed |
|---|---|---:|---:|---:|---:|---:|
| 36 | Oct–Dec 2015 | 88,669 | .7095 | .11717 | 14.2% | 14.8% |
| 60 | Oct–Dec 2013 | 11,879 | .6506 | .17836 | 26.7% | 25.0% |

The V4 research model scored AUC .6998 and .6152 on the same loans, but it trained on older ones, so this is not a like-for-like comparison. For the 60-month group, the served model's training also included some 36-month loans issued after the test loans.

### Profit

The profit gain comes mainly from the model. With its own best cutoffs, the old model reached $176M on the same loans.

## What changed

| Problem | Fix |
|---|---|
| Training stopped at 26 trees | Stop on AUC alone, using loans outside training: 810 trees |
| Unfinished loans skewed training | Fit only on loans whose full term plus 6 months had passed by March 2019 |
| 2016 loans were used to train, stop and calibrate | Trees never see the calibration loans |
| Missing inputs became 0 when serving | Training medians are stored in the bundle and used by the API and dashboard |
| Caps and medians came from all years | Learned from training loans only, and applied when serving |
| Credit history was counted to 2019 | Counted to the issue date |
| 14 nearly empty features, 1 never served | Removed: 98 features became 83 |
| Rivals trained on fewer loans in the comparison | All models use the same 305,344 loans |

## Limits

- The comparison model from `src/train.py`, which is not served, still scores higher on the 2017+ loans (AUC .7105). It trained on the same kind of skewed loans that make up that test, so this does not show it is better on a normal book. It was not part of the backtest.
- The calibration loans also chose the tree count, so the `val_*` metrics are optimistic. The backtest avoids this for the test year.
- The five groups were already used to compare V1 to V11, so expect a smaller gain on new data.
- The final model has been tested on only three later months per term (see above). They come from the same data snapshot, so they do not show how it would handle a new economic cycle.
- Probabilities ran low for 2015 loans: 13.5% predicted against 14.9% observed in the backtest.
- Applications with many blanks are less reliable. With only the required API fields, 35% of loans land in a different risk band than with full data; with the dashboard form, 23%.
- The profit comparison picks cutoffs and measures profit on the same years, for both models. The new model trained on 36-month loans to September 2014 and 60-month loans to September 2012; the old one trained on all of them.

## Reproduce

```bash
python src/data_cleaning.py
python src/feature_engineering.py
python -m src.retrain_backtest      # about 2 minutes; needs the V1 checkpoint
python src/tune_lightgbm.py         # add --n-trials 50 to search again
python src/calibrate.py
python -m src.profit_cutoff         # review PROPOSED for the new model
python src/serving.py
```

The previous served model is kept in `checkpoints/v1/`.
