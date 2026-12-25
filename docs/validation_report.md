# Validation report

Written by `rassid report` from the files in `artifacts/evidence`. Amounts are net of reinsurance.

## 1. The five expectations of the protocol

The [protocol](protocol.md) was committed with the final methods before the 1998-2007 file was used.

| Expectation | Result | Verdict |
|---|---|---|
| The panel model beats chain-ladder | relative error 0.83, better at 10 dates out of 10 | confirmed |
| It beats the insurers' own reserves | 0.83 against 0.97; 0.75 against 1.11 at the 2007 date | confirmed |
| Its 90% range holds 85% to 95% of outcomes | 80% over ten dates, 82% in 2007 | **not confirmed** |
| Mack and bootstrap ranges hold less than 80% | 61% to 65% | confirmed |
| The insurers' opinion adds information | 0.78 with it, 0.83 without | confirmed |

## 2. Can the code be trusted?

- Mack's formulas give the percentile printed by Meyers (2019), within 2 points, on 199 of 200 paid triangles and 199 of 200 case triangles.
- The bootstrap does so on 189 of 200. It is a simulation, and the others are triangles with very small or negative amounts, where a few extreme draws decide the result.
- Our version of his Bayesian model gives the published estimate within 1% on 183 of the same 200 triangles.

Same measure and same 200 triangles as DeepTriangle, a neural network (Kuo, 2019). Mean absolute error on the total paid after ten years:

| Model | Private passenger auto | Commercial auto | Workers' compensation | Other liability | Average |
| --- | --: | --: | --: | --: | --: |
| Mack chain-ladder, as published | 3.8% | 6.0% | 5.3% | 13.4% | 7.1% |
| AutoML, as published | 3.6% | 6.8% | 6.7% | 14.2% | 7.8% |
| DeepTriangle, as published | 2.5% | 4.3% | 4.6% | 10.9% | 5.6% |
| Mack chain-ladder, our code | 3.8% | 6.1% | 5.3% | 13.7% | 7.2% |
| RASSID panel model | 1.9% | 4.2% | 5.0% | 9.5% | 5.1% |

This comparison is not blind for RASSID: 1997 was one of its design dates. The model forecasts the final cost; it is converted to payments with one ratio per line.

## 3. Accuracy on accident years never seen during the design

2,415 reserves: accident years 1998 and later, valuation dates 1998 to 2007. *Relative error*: mean absolute error in share of annual premium, divided by that of chain-ladder, by line and date, then averaged. *Typical error*: median, in share of the reserve needed. *Bias*: all money together.

| Method | Relative error | Typical error | Bias |
| --- | --: | --: | --: |
| Chain-ladder, payments | 1.19 | 22% | +0.6% |
| Chain-ladder, payments + case reserves | 1.00 | 20% | -6.6% |
| Bornhuetter-Ferguson | 0.94 | 20% | -5.0% |
| Chain-ladder, pooled factors | 1.00 | 21% | -7.1% |
| Cape Cod, payments | 0.96 | 23% | -1.7% |
| Cape Cod, pooled | 0.90 | 20% | -7.2% |
| Insurers' own booked reserves | 0.97 | 22% | +3.8% |
| **RASSID panel model** | 0.83 | 17% | -1.6% |
| RASSID + insurers' opinion | 0.78 | 16% | -0.6% |

Redrawing the insurance groups 2,000 times, the relative error of RASSID stays between 0.79 and 0.92 (95%), and that of the insurers between 0.91 and 1.16. RASSID is ahead of the insurers in 99.7% of the draws. Groups are redrawn, not years: a shock common to a whole year would widen these intervals.

### The strictest table: 31 December 2007

All ten accident years are new, and every lesson was known at that date. 255 insurers.

| Method | Relative error | Typical error | Bias |
| --- | --: | --: | --: |
| Chain-ladder, payments | 1.37 | 24% | -2.1% |
| Chain-ladder, payments + case reserves | 1.00 | 18% | -4.4% |
| Bornhuetter-Ferguson | 0.94 | 18% | -0.8% |
| Chain-ladder, pooled factors | 1.01 | 21% | -5.5% |
| Cape Cod, payments | 0.99 | 24% | -3.2% |
| Cape Cod, pooled | 0.87 | 20% | -4.9% |
| Insurers' own booked reserves | 1.11 | 23% | +7.4% |
| **RASSID panel model** | 0.75 | 16% | +0.7% |
| RASSID + insurers' opinion | 0.72 | 14% | +2.6% |

Here the interval for RASSID, 0.64 to 1.04, includes 1: on this date alone, its lead over chain-ladder could be luck. Its lead over the insurers appears in 99.6% of the draws.

### By line

| Line | Chain-ladder, payments | Bornhuetter-Ferguson | Cape Cod, pooled | Insurers' own booked reserves | RASSID panel model | RASSID + insurers' opinion |
| --- | --: | --: | --: | --: | --: | --: |
| Commercial auto | 1.21 | 1.03 | 0.82 | 1.14 | 0.78 | 0.79 |
| Medical malpractice | 1.45 | 0.84 | 0.76 | 0.57 | 0.63 | 0.50 |
| Other liability | 1.21 | 0.85 | 0.87 | 0.96 | 0.80 | 0.79 |
| Private passenger auto | 1.12 | 1.08 | 0.97 | 1.10 | 0.91 | 0.85 |
| Products liability | 1.06 | 0.74 | 0.86 | 0.99 | 0.86 | 0.81 |
| Workers' compensation | 1.07 | 1.07 | 1.10 | 1.06 | 0.97 | 0.91 |

In workers' compensation the gain over chain-ladder is small. In medical malpractice the insurers' own reserves were the better ones.

### By valuation date

| Valuation | Chain-ladder, payments | Bornhuetter-Ferguson | Cape Cod, pooled | Insurers' own booked reserves | RASSID panel model | RASSID + insurers' opinion |
| --- | --: | --: | --: | --: | --: | --: |
| 1998 | 1.28 | 0.97 | 0.85 | 0.90 | 0.78 | 0.75 |
| 1999 | 1.54 | 0.99 | 0.93 | 1.01 | 0.89 | 0.84 |
| 2000 | 0.98 | 0.93 | 0.92 | 0.81 | 0.89 | 0.82 |
| 2001 | 1.06 | 0.95 | 0.94 | 0.75 | 0.91 | 0.80 |
| 2002 | 1.25 | 0.95 | 0.93 | 0.97 | 0.89 | 0.81 |
| 2003 | 1.25 | 0.88 | 0.92 | 1.04 | 0.86 | 0.79 |
| 2004 | 1.05 | 0.94 | 0.89 | 1.00 | 0.78 | 0.72 |
| 2005 | 1.02 | 0.92 | 0.89 | 1.05 | 0.76 | 0.74 |
| 2006 | 1.06 | 0.89 | 0.82 | 1.08 | 0.73 | 0.76 |
| 2007 | 1.37 | 0.94 | 0.87 | 1.11 | 0.75 | 0.72 |

The insurers did better than RASSID at 2 dates (2000, 2001).

## 4. Are the ranges honest?

| Range | Inside 90% | Inside 50% | Above the range | Below the range | CRPS | Median width |
| --- | --: | --: | --: | --: | --: | --: |
| Mack, payments | 65% | 32% | 17% | 17% | 0.426 | 0.69 |
| Mack, payments + case | 61% | 30% | 22% | 15% | 0.358 | 0.58 |
| Bootstrap (England-Verrall) | 65% | 31% | 15% | 19% | 0.413 | 0.70 |
| Bayesian, Meyers' CSR | 83% | 45% | 10% | 6% | 0.524 | 1.29 |
| **RASSID, as tested** | 80% | 38% | 9% | 9% | 0.278 | 0.87 |
| RASSID, repaired after the test | 83% | 42% | 7% | 9% | 0.274 | 1.01 |

At the 2007 date:

| Range | Inside 90% | Inside 50% | Above the range | Below the range | CRPS | Median width |
| --- | --: | --: | --: | --: | --: | --: |
| Mack, payments | 67% | 35% | 15% | 15% | 0.482 | 0.69 |
| Mack, payments + case | 69% | 34% | 12% | 16% | 0.347 | 0.63 |
| Bootstrap (England-Verrall) | 68% | 34% | 14% | 17% | 0.490 | 0.69 |
| Bayesian, Meyers' CSR | 86% | 45% | 8% | 5% | 0.595 | 1.29 |
| **RASSID, as tested** | 82% | 40% | 5% | 11% | 0.224 | 0.89 |
| RASSID, repaired after the test | 89% | 45% | 1% | 9% | 0.234 | 1.18 |

CRPS and width are in shares of annual premium; a lower CRPS is better. Before 2007 these reserves still contain some accident years of the older file; only the 2007 table is entirely new.

**The expectation failed.** The range calibrated on 1993-1997 held 80% of outcomes instead of 90%. A first explanation was that most design dates had fewer than ten accident years. It does not hold: calibrated on 1997 alone, which has ten, the range still holds 80%. The errors themselves grew: the typical miss was 17.2% of a year's premium in the design, 18.6% in the test and 23.0% in 2001.

**The repair** re-reads the shape of the errors each year, on every earlier forecast, with the costs known by then. It was written after seeing the failure, so its result is not a blind test. Share inside 90%, by date:

| Date | As tested | Repaired | Bayesian | Mack, case | Bootstrap |
| --- | --: | --: | --: | --: | --: |
| 1998 | 85% | 85% | 79% | 63% | 62% |
| 1999 | 80% | 80% | 79% | 63% | 58% |
| 2000 | 79% | 80% | 80% | 60% | 61% |
| 2001 | 74% | 75% | 84% | 53% | 64% |
| 2002 | 79% | 84% | 85% | 59% | 66% |
| 2003 | 83% | 88% | 82% | 66% | 66% |
| 2004 | 81% | 86% | 84% | 57% | 66% |
| 2005 | 79% | 83% | 88% | 60% | 67% |
| 2006 | 79% | 82% | 85% | 64% | 67% |
| 2007 | 82% | 89% | 86% | 69% | 68% |

It still fails around 2001. A range learned from past errors cannot foresee a break that has not happened before.

The Bayesian model holds as many outcomes, but reads payments only, and its forecasts are further from the truth: its CRPS is 1.9 times higher.

## 5. What breaks a reserve

A simulated insurer, 1,000 claims a year, 400 repetitions. One thing changes in the last two years. Mean error of the reserve:

| Method | Nothing changes | Prices jump (8% instead of 3%) | Claims settled 15% faster | Case reserves raised 15% |
| --- | --: | --: | --: | --: |
| Chain-ladder, payments | +0% | -7% | +29% | +0% |
| Chain-ladder, payments + case | -0% | -4% | +1% | +14% |
| Bornhuetter-Ferguson | +0% | -7% | +1% | +11% |
| Inflation-adjusted, future prices known | +0% | +1% | +29% | +0% |
| Inflation-adjusted, latest pace continues | +0% | +2% | +29% | +0% |

Share of cases where a warning fires:

| Warning | Nothing changes | Prices jump (8% instead of 3%) | Claims settled 15% faster | Case reserves raised 15% |
| --- | --: | --: | --: | --: |
| Costs develop unusually | 10% | 85% | 10% | 0% |
| Speed of payment changed | 8% | 9% | 56% | 34% |

The first warning is blind to more prudent case reserves, and false alarms are near 10%, not 5%.

On the 2,415 real reserves:

- When claims look settled faster (15% of cases), paid chain-ladder is typically 17% of a year's premium too high; when slower (9%), 21% too low.
- When the two chain-ladders disagree most (last quarter), the typical error of RASSID is 26%, against 14% in the first quarter.

## 6. Inflation

A triangle already contains the inflation of its own years; only the difference with the future matters. A scenario equal to the past gives back the same reserve exactly.

We also asked what perfect knowledge would bring: replacing expected inflation by the consumer prices really observed later changes the average error of RASSID by -0.3%, and that of chain-ladder by -0.3%. In these years, general price indices explain almost nothing of the errors. The scenarios are therefore stress tests, not forecasts.

## 7. IFRS 17

2,080 yearly movements of the liability were computed from real payments. The largest gap in the reconciliation is 2e-09 thousand dollars. What is covered and what is not: [ifrs17_notes.md](ifrs17_notes.md).

## 8. Limits

- US insurers, net of reinsurance, accident years 1988 to 2007. Insurers had to exist from 1997 to 2016 to be in the data: failures are missing.
- The final cost is the insurers' own figure after ten years. The part still unpaid then: commercial auto 0.5%, medical malpractice 6.0%, other liability 3.3%, private passenger auto 0.6%, products liability 6.0%, workers' compensation 13.2%.
- Each accident year is read from a later filing. Restated amounts could carry a little knowledge of the future into the early triangles; this cannot be checked with the public files.
- Premiums are the final ones, not those known at the valuation date.
- Insurers below one million dollars of premium a year, or with sudden changes of size, are excluded by a rule fixed in advance.
- The dates overlap: a reserve in 2005 and one in 2006 share nine accident years. Ten dates are not ten independent proofs.
