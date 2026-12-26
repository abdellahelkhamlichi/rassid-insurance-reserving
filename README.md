# RASSID: how much should an insurer set aside?

**[Open the interactive page](https://abdellahelkhamlichi.github.io/rassid-insurance-reserving/)**

A claim can be paid over ten years. Every 31 December, an insurer must say what its old claims will still cost, and how sure it is.
RASSID answers with actuarial methods and a model that learns from hundreds of insurers, then does what is rarely possible: it compares
each answer with what was really paid.

**The finding that shaped it:** the usual "90% ranges" held 61% to 65% of outcomes on real insurers. RASSID measures its doubt on real past
errors and does better, but its first promise also failed, and the repository says so.

*Résumé en français : [README.fr.md](README.fr.md)*

## Results

<!-- results -->
| Question | Result |
| --- | --- |
| Error against chain-ladder, ten year ends | 0.83 (95%: 0.79 to 0.92); insurers' own reserves 0.97 |
| Same, 31 December 2007, all data new | 0.75; insurers 1.11 |
| Typical miss on the reserve needed | 17%; insurers 22%, chain-ladder 20% |
| Outcomes inside the 90% range | Mack 61%, bootstrap 65%, RASSID 80%: **below its own promise** |
| After a repair made with hindsight | 83% over ten dates, 89% at the last one |
| Published results reproduced | Mack on 199 of 200 triangles, bootstrap on 189 |
| Neural network benchmark (not blind) | average error 5.1%, DeepTriangle 5.6% |
<!-- /results -->

The methods and five expectations were [committed](docs/protocol.md) before the 1998-2007 data was opened. Four were confirmed, one was not.
Full detail: [validation report](docs/validation_report.md).

## Run it

```bash
git clone https://github.com/abdellahelkhamlichi/rassid-insurance-reserving && cd rassid-insurance-reserving
docker compose up            # API on http://localhost:8000/docs, page on http://localhost:8080
```

Without Docker:

```bash
pip install -e ".[dev]"
rassid download              # source data, pinned and checked by SHA-256
rassid serve                 # API
rassid pdf --language fr     # two-page report on a real insurer (examples in docs/examples)
make all                     # rebuild every number, about 3 minutes on 2 cores
pytest
```

The Bayesian comparison takes 20 minutes more and is optional: `pip install -e ".[bayes]"`, then `rassid bayes`. Its results are stored.

## How it works

```mermaid
flowchart LR
  A[Schedule P triangles<br>665 insurer-lines, 20 years] --> B[Snapshot<br>only what was known]
  B --> C[Chain-ladder, Mack, bootstrap<br>Bornhuetter-Ferguson, Cape Cod]
  B --> D[Lessons: past triangles<br>and how they were corrected]
  D --> E[Panel model]
  C --> E
  E --> F[Reserve and range<br>from real past errors]
  F --> G[Inflation scenarios]
  F --> H[IFRS 17 liability<br>and yearly movement]
  F --> I[Test against outcomes]
  F --> J[API, page, PDF report]
```

| Part | What to look at |
|---|---|
| The future is kept out | [`panel.py`](src/rassid/data/panel.py), [`test_no_future.py`](tests/test_no_future.py) |
| Mack and bootstrap for hundreds of triangles at once | [`chain_ladder.py`](src/rassid/methods/chain_ladder.py), [`bootstrap.py`](src/rassid/methods/bootstrap.py) |
| Borrowing strength from other insurers (credibility) | [`classic.py`](src/rassid/methods/classic.py) |
| The panel model | [`panel_model.py`](src/rassid/methods/panel_model.py), [model card](docs/model_card.md) |
| Ranges learned from past errors | [`intervals.py`](src/rassid/intervals.py) |
| A simulated insurer where one thing changes at a time | [`claims.py`](src/rassid/sim/claims.py), [`experiment.py`](src/rassid/sim/experiment.py) |
| IFRS 17 liability and movement | [`lic.py`](src/rassid/ifrs17/lic.py), [notes](docs/ifrs17_notes.md) |

## Choices worth questioning

- **The correction, not the reserve, is learned.** The model starts from an actuarial estimate and adds a bounded correction. An actuary can
  read both parts.
- **A regression does almost as well as the trees.** On the design data, 0.76 against 0.75 for trees, and 0.73 for their
  average.
- **No model per claim.** The public data has no individual claims. Training such a model on claims we simulate ourselves would only prove
  that it can find our own rules. The simulator is used to explain errors instead.
- **Inflation as a stress, not a forecast.** Knowing future consumer prices exactly would have changed the error by 0.3%.
- **The repair is labelled.** The improved range was designed after seeing the first one fail, so its result is not a blind test.

## Limits

US insurers that survived from 1997 to 2016, net of reinsurance, accident years up to 2007. Ten dates that overlap are not ten independent
proofs. In 2000-2001 and in medical malpractice, the insurers' own reserves were better. Not for setting real reserves.

## Data and licence

- Loss triangles: "Loss Reserving Data Pulled from NAIC Schedule P", Casualty Actuarial Society. Accident years 1988-1997 compiled by
  Glenn Meyers and Peng Shi, 1998-2007 compiled for the CAS by S&P Global Market Intelligence. Downloaded at pinned versions from public
  copies ([reservetestr](https://github.com/problemofpoints/reservetestr), [chainladder-python](https://github.com/casact/chainladder-python))
  and not redistributed here. Insurers appear by code only.
- Published results: Meyers, *Stochastic Loss Reserving Using Bayesian MCMC Models*, 2nd edition, CAS Monograph 8 (2019); Kuo,
  *DeepTriangle* (2019).
- Treasury yields and consumer prices: US Treasury and Bureau of Labor Statistics, public domain.
- Code: MIT. Not affiliated with any of the above.

Built by Abdellah El Khamlichi, MSc Finance, Actuarial Science and Data Science.
