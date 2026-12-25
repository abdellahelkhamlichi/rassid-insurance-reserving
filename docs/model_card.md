# Model card: RASSID panel model

**Purpose.** Estimate the final cost of the last ten accident years of a non-life insurer, from its paid and case-incurred triangles and its premiums.

**How it works.** A pooled Cape Cod estimate gives the starting point. The model adds a correction, in share of premium, learned from past
triangles of all insurers and the cost known later. The correction is the average of two learners: a Huber regression for each line and age
(eight inputs), and LightGBM trees (fourteen inputs). Everything is saved as text in `artifacts/models/independent`.

**Learned from.** Triangles of US insurers at the end of 1990 to 2007, with costs known up to 2016 for the live model. In the tests, each
date uses only what was known at that date.

**Inputs.** Premium, payments, case reserves, size, growth, and five actuarial estimates computed from them. The assisted version also reads
the insurer's booked reserve. The API uses the version without it.

**Performance and doubt.** See the [validation report](validation_report.md). The 90% range held fewer outcomes than announced.

**Do not use it for**

- setting real reserves without a qualified actuary;
- another country, another period or another line without testing it there first;
- insurers with less than one million dollars of yearly premium, or whose business changed suddenly;
- ranking or judging the insurers in the data.

**Known weak points.** Small gain in workers' compensation; worse than the insurers themselves in medical malpractice and in 2000-2001;
blind to a break that has never happened before.
