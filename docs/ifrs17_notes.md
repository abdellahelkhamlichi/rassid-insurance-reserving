# IFRS 17: what is covered

RASSID computes the **liability for incurred claims** (LIC): claims that have already happened, reported or not, and are not fully paid.

| Element | What is done |
|---|---|
| Future payments | Final cost of the panel model minus payments to date, spread over the coming years with the payment pattern of the insurer and its line |
| After ten years | The unpaid rest is paid over ten more years, each 25% smaller than the one before. An assumption, in `configs/rassid.yaml` |
| Discounting | US Treasury yields of the valuation date, bootstrapped to yearly factors, payments in mid-year. No illiquidity premium |
| Risk adjustment | 75% level of the reserve distribution, or a cost of capital of 6% a year on the capital held up to 99.5%. The equivalent confidence level is always given |
| Movement | New claims, change on past claims, unwinding of the discount, change in rates, change in risk adjustment, payments. The lines add up to the closing amount exactly |

## What is left out

- The liability for remaining coverage, under any model (premium allocation, general, variable fee). The data has no unearned premium.
- Reinsurance held: the data is already net.
- Grouping of contracts by portfolio, year and profitability.
- The option to send the effect of rates to other comprehensive income: that effect is on its own line, so the split can be made.
- Expenses other than those allocated to claims.

## Simplifications to know

- The accident year that turns ten leaves the data. Its remaining liability gets its own line instead of being followed further.
- The amounts are historical: IFRS 17 did not exist in 1998-2007. This applies its logic to real figures; it is not a restatement.
- The scenarios of inflation are shown beside the liability and are not added to it.
