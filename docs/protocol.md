# Test protocol

Written and committed before the 1998-2007 file was used. The commit that adds this page also contains the final code of every method.

## What was used to design the methods

- The older file only: accident years 1988-1997, with their outcomes up to 2006.
- Valuation dates 1993 to 1997. At each date the methods see only what was known then.
- Choices made by looking at these dates: averaging the two learners, basing the correction on Cape Cod rather than on chain-ladder,
  the shape of the interval formula. About 30 variants were compared; the results moved little between them (0.73 to 0.79).
- Never tuned: the three constants of `classic.py`, the eligibility rules, the clipping limits.

## What was known about the newer file

Its columns, its row counts, the minimum, median, mean and maximum of each column, and which insurers it contains. No triangle,
estimate or error was computed on it. It is also general knowledge that US insurers under-reserved around 1998-2001 and
over-reserved in the years after 2003.

## The test

- **Main table:** accident years 1998 and later, valuation dates 1998 to 2007. No outcome in it was available to the design.
- **Strictest table:** valuation date 2007. All ten accident years are new, and everything the method learned from was known in 2007.
- Models are retrained at each date with the lessons known at that date. The interval formula stays as calibrated on 1993-1997.
- Same eligibility rules, same code, one run.

## Measures

1. Relative error: mean absolute error of the reserve in shares of annual premium, divided by that of the case chain-ladder, by line and
   date, then averaged.
2. Typical error (median, in share of the reserve needed) and bias (in money).
3. Share of outcomes inside the 90% interval, and the CRPS.

## Expectations, to be confirmed or not

| # | Expectation | Confirmed if |
|---|---|---|
| 1 | The panel model beats chain-ladder | relative error below 1 on average and at 8 dates out of 10 |
| 2 | It beats the insurers' own booked reserves | lower relative error than the insurers |
| 3 | Its 90% interval is honest | between 85% and 95% of outcomes inside |
| 4 | The published intervals are too narrow | Mack and bootstrap below 80% |
| 5 | The insurers' own opinion adds information | the assisted model beats the independent one |
