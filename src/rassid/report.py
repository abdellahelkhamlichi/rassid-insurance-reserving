"""Write the validation report and the results table of the two READMEs from the evidence files, so that no number is typed by hand."""

from __future__ import annotations

import re

import pandas as pd

from rassid.config import ROOT, settings
from rassid.site.build import read, table

NAMES = {"chain_ladder_paid": "Chain-ladder, payments", "chain_ladder_case": "Chain-ladder, payments + case reserves",
         "bornhuetter_ferguson": "Bornhuetter-Ferguson", "pooled_chain_ladder": "Chain-ladder, pooled factors",
         "cape_cod_paid": "Cape Cod, payments", "cape_cod_case": "Cape Cod, pooled", "insurer": "Insurers' own booked reserves",
         "rassid": "**RASSID panel model**", "rassid_assisted": "RASSID + insurers' opinion"}
RANGES = {"mack_paid": "Mack, payments", "mack_case": "Mack, payments + case", "bootstrap": "Bootstrap (England-Verrall)",
          "bayesian": "Bayesian, Meyers' CSR", "rassid_frozen": "**RASSID, as tested**", "rassid_rolling": "RASSID, repaired after the test"}
WORLDS = {"steady": "Nothing changes", "inflation_shock": "Prices jump (8% instead of 3%)", "faster_settlement": "Claims settled 15% faster",
          "more_prudent_case_reserves": "Case reserves raised 15%"}


def pc(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def markdown(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in [head, ["---"] + ["--:"] * (len(head) - 1), *rows]])


def _accuracy(name: str) -> str:
    t = table(name).set_index("method")
    return markdown(["Method", "Relative error", "Typical error", "Bias"],
                    [[label, f"{t.relative_error[m]:.2f}", pc(t.typical_error[m]), f"{100 * t.bias[m]:+.1f}%"] for m, label in NAMES.items()])


def _ranges(name: str) -> str:
    t = table(name).set_index("method")
    return markdown(["Range", "Inside 90%", "Inside 50%", "Above the range", "Below the range", "CRPS", "Median width"],
                    [[label, pc(t.inside_90[m]), pc(t.inside_50[m]), pc(t.above[m]), pc(t.below[m]), f"{t.crps[m]:.3f}", f"{t.width[m]:.2f}"]
                     for m, label in RANGES.items()])


def _grid(name: str, rows: str, columns: list[str], labels: dict, digits: int = 2) -> str:
    t = table(name).set_index(rows)
    lines = settings()["lines"]
    return markdown([rows.capitalize(), *[labels[c].strip("*") for c in columns]],
                    [[lines.get(k, str(k)), *[f"{t.loc[k, c]:.{digits}f}" for c in columns]] for k in t.index])


def write() -> None:
    doubt, check, warn, sight = (read(n) for n in ("test_doubt", "published_check", "warnings_real", "inflation_foresight_summary"))
    summary, last = table("test_summary").set_index("method"), table("test_summary_2007").set_index("method")
    spans, spans_last = table("interval_summary").set_index("method"), table("interval_summary_2007").set_index("method")
    by_date = table("interval_by_date").pivot(index="valuation", columns="method", values="inside_90")
    errors = table("simulation_errors").pivot(index="method", columns="world", values="bias")
    alarms = table("simulation_alarms").pivot(index="world", columns="warning", values="alarm_rate")
    deep, late = table("published_deep_triangle").set_index("model"), read("still_unpaid")
    bayes, fail = read("published_bayesian"), read("interval_failure")
    years = table("test_by_date").set_index("valuation")
    lic = read("lic_check")
    ci, ci_last = doubt["all_new_years"]["interval_95"], doubt["2007"]["interval_95"]
    quarter = warn["typical_error_by_quarter_of_disagreement"]
    better = int((years.insurer < years.rassid).sum())
    kept = lambda flag: "confirmed" if flag else "**not confirmed**"  # noqa: E731
    names = settings()["lines"]
    simulated = {"chain_ladder_paid": "Chain-ladder, payments", "chain_ladder_case": "Chain-ladder, payments + case",
                 "bornhuetter_ferguson": "Bornhuetter-Ferguson", "inflation_adjusted_known_future": "Inflation-adjusted, future prices known",
                 "inflation_adjusted_latest_pace": "Inflation-adjusted, latest pace continues"}
    text = f"""# Validation report

Written by `rassid report` from the files in `artifacts/evidence`. Amounts are net of reinsurance.

## 1. The five expectations of the protocol

The [protocol](protocol.md) was committed with the final methods before the 1998-2007 file was used.

| Expectation | Result | Verdict |
|---|---|---|
| The panel model beats chain-ladder | relative error {summary.relative_error['rassid']:.2f}, better at {summary.dates_better_than_chain_ladder['rassid'] * 10:.0f} dates out of 10 | {kept(summary.relative_error['rassid'] < 1)} |
| It beats the insurers' own reserves | {summary.relative_error['rassid']:.2f} against {summary.relative_error['insurer']:.2f}; {last.relative_error['rassid']:.2f} against {last.relative_error['insurer']:.2f} at the 2007 date | {kept(summary.relative_error['rassid'] < summary.relative_error['insurer'])} |
| Its 90% range holds 85% to 95% of outcomes | {pc(spans.inside_90['rassid_frozen'])} over ten dates, {pc(spans_last.inside_90['rassid_frozen'])} in 2007 | {kept(0.85 <= spans.inside_90['rassid_frozen'] <= 0.95)} |
| Mack and bootstrap ranges hold less than 80% | {pc(spans.inside_90['mack_case'])} to {pc(spans.inside_90['mack_paid'])} | {kept(spans.inside_90[['mack_case', 'mack_paid', 'bootstrap']].max() < 0.8)} |
| The insurers' opinion adds information | {summary.relative_error['rassid_assisted']:.2f} with it, {summary.relative_error['rassid']:.2f} without | {kept(summary.relative_error['rassid_assisted'] < summary.relative_error['rassid'])} |

## 2. Can the code be trusted?

- Mack's formulas give the percentile printed by Meyers (2019), within 2 points, on {check['Mack Paid']['within_2_points']} of 200 paid triangles and {check['Mack Incurred']['within_2_points']} of 200 case triangles.
- The bootstrap does so on {check['ODP']['within_2_points']} of 200. It is a simulation, and the others are triangles with very small or negative amounts, where a few extreme draws decide the result.
- Our version of his Bayesian model gives the published estimate within 1% on {bayes['estimate_within_1_percent']} of the same 200 triangles.

Same measure and same 200 triangles as DeepTriangle, a neural network (Kuo, 2019). Mean absolute error on the total paid after ten years:

{markdown(['Model', *[names[c] for c in deep.columns[:4]], 'Average'], [[k, *[pc(v, 1) for v in row]] for k, row in zip(deep.index, deep.to_numpy(), strict=True)])}

This comparison is not blind for RASSID: 1997 was one of its design dates. The model forecasts the final cost; it is converted to payments with one ratio per line.

## 3. Accuracy on accident years never seen during the design

{doubt['cases']:,} reserves: accident years 1998 and later, valuation dates 1998 to 2007. *Relative error*: mean absolute error in share of annual premium, divided by that of chain-ladder, by line and date, then averaged. *Typical error*: median, in share of the reserve needed. *Bias*: all money together.

{_accuracy('test_summary')}

Redrawing the insurance groups 2,000 times, the relative error of RASSID stays between {ci['rassid'][0]:.2f} and {ci['rassid'][1]:.2f} (95%), and that of the insurers between {ci['insurer'][0]:.2f} and {ci['insurer'][1]:.2f}. RASSID is ahead of the insurers in {pc(doubt['all_new_years']['rassid_better_than_insurer'], 1)} of the draws. Groups are redrawn, not years: a shock common to a whole year would widen these intervals.

### The strictest table: 31 December 2007

All ten accident years are new, and every lesson was known at that date. {doubt['cases_2007']} insurers.

{_accuracy('test_summary_2007')}

Here the interval for RASSID, {ci_last['rassid'][0]:.2f} to {ci_last['rassid'][1]:.2f}, includes 1: on this date alone, its lead over chain-ladder could be luck. Its lead over the insurers appears in {pc(doubt['2007']['rassid_better_than_insurer'], 1)} of the draws.

### By line

{_grid('test_by_line', 'line', ['chain_ladder_paid', 'bornhuetter_ferguson', 'cape_cod_case', 'insurer', 'rassid', 'rassid_assisted'], NAMES)}

In workers' compensation the gain over chain-ladder is small. In medical malpractice the insurers' own reserves were the better ones.

### By valuation date

{_grid('test_by_date', 'valuation', ['chain_ladder_paid', 'bornhuetter_ferguson', 'cape_cod_case', 'insurer', 'rassid', 'rassid_assisted'], NAMES)}

The insurers did better than RASSID at {better} dates ({', '.join(str(v) for v in years.index[years.insurer < years.rassid])}).

## 4. Are the ranges honest?

{_ranges('interval_summary')}

At the 2007 date:

{_ranges('interval_summary_2007')}

CRPS and width are in shares of annual premium; a lower CRPS is better. Before 2007 these reserves still contain some accident years of the older file; only the 2007 table is entirely new.

**The expectation failed.** The range calibrated on 1993-1997 held {pc(spans.inside_90['rassid_frozen'])} of outcomes instead of 90%. A first explanation was that most design dates had fewer than ten accident years. It does not hold: calibrated on 1997 alone, which has ten, the range still holds {pc(fail['inside_90_if_calibrated_on_full_triangles_only'])}. The errors themselves grew: the typical miss was {pc(fail['typical_error_design'], 1)} of a year's premium in the design, {pc(fail['typical_error_test'], 1)} in the test and {pc(fail['typical_error_2001'], 1)} in 2001.

**The repair** re-reads the shape of the errors each year, on every earlier forecast, with the costs known by then. It was written after seeing the failure, so its result is not a blind test. Share inside 90%, by date:

{markdown(['Date', 'As tested', 'Repaired', 'Bayesian', 'Mack, case', 'Bootstrap'], [[str(v), *[pc(by_date.loc[v, m]) for m in ('rassid_frozen', 'rassid_rolling', 'bayesian', 'mack_case', 'bootstrap')]] for v in by_date.index])}

It still fails around 2001. A range learned from past errors cannot foresee a break that has not happened before.

The Bayesian model holds as many outcomes, but reads payments only, and its forecasts are further from the truth: its CRPS is {spans.crps['bayesian'] / spans.crps['rassid_rolling']:.1f} times higher.

## 5. What breaks a reserve

A simulated insurer, 1,000 claims a year, 400 repetitions. One thing changes in the last two years. Mean error of the reserve:

{markdown(['Method', *WORLDS.values()], [[label, *[f"{100 * errors.loc[m, w]:+.0f}%" for w in WORLDS]] for m, label in simulated.items()])}

Share of cases where a warning fires:

{markdown(['Warning', *WORLDS.values()], [[label, *[pc(alarms.loc[w, a]) for w in WORLDS]] for a, label in (('calendar_drift', 'Costs develop unusually'), ('settlement_drift', 'Speed of payment changed'))])}

The first warning is blind to more prudent case reserves, and false alarms are near 10%, not 5%.

On the {doubt['cases']:,} real reserves:

- When claims look settled faster ({pc(warn['flagged_faster'])} of cases), paid chain-ladder is typically {pc(warn['chain_ladder_paid_when_settlement_looks_faster'])} of a year's premium too high; when slower ({pc(warn['flagged_slower'])}), {pc(-warn['chain_ladder_paid_when_settlement_looks_slower'])} too low.
- When the two chain-ladders disagree most (last quarter), the typical error of RASSID is {pc(quarter['rassid'][3])}, against {pc(quarter['rassid'][0])} in the first quarter.

## 6. Inflation

A triangle already contains the inflation of its own years; only the difference with the future matters. A scenario equal to the past gives back the same reserve exactly.

We also asked what perfect knowledge would bring: replacing expected inflation by the consumer prices really observed later changes the average error of RASSID by {100 * sight['rassid']:+.1f}%, and that of chain-ladder by {100 * sight['chain_ladder_case']:+.1f}%. In these years, general price indices explain almost nothing of the errors. The scenarios are therefore stress tests, not forecasts.

## 7. IFRS 17

{lic['movements']:,} yearly movements of the liability were computed from real payments. The largest gap in the reconciliation is {lic['largest_gap']:.0e} thousand dollars. What is covered and what is not: [ifrs17_notes.md](ifrs17_notes.md).

## 8. Limits

- US insurers, net of reinsurance, accident years 1988 to 2007. Insurers had to exist from 1997 to 2016 to be in the data: failures are missing.
- The final cost is the insurers' own figure after ten years. The part still unpaid then: {', '.join(f"{names[k].lower()} {pc(v, 1)}" for k, v in late.items())}.
- Each accident year is read from a later filing. Restated amounts could carry a little knowledge of the future into the early triangles; this cannot be checked with the public files.
- Premiums are the final ones, not those known at the valuation date.
- Insurers below one million dollars of premium a year, or with sudden changes of size, are excluded by a rule fixed in advance.
- The dates overlap: a reserve in 2005 and one in 2006 share nine accident years. Ten dates are not ten independent proofs.
"""
    (ROOT / "docs" / "validation_report.md").write_text(text)
    _readme(summary, last, spans, spans_last, check, doubt, ci, deep)


def _readme(summary: pd.DataFrame, last: pd.DataFrame, spans: pd.DataFrame, spans_last: pd.DataFrame, check, doubt, ci, deep) -> None:
    s, t = summary.relative_error, summary.typical_error
    a, b = spans.inside_90, spans_last.inside_90
    mean = deep.average
    english = [
        ["Error against chain-ladder, ten year ends", f"{s['rassid']:.2f} (95%: {ci['rassid'][0]:.2f} to {ci['rassid'][1]:.2f}); insurers' own reserves {s['insurer']:.2f}"],
        ["Same, 31 December 2007, all data new", f"{last.relative_error['rassid']:.2f}; insurers {last.relative_error['insurer']:.2f}"],
        ["Typical miss on the reserve needed", f"{pc(t['rassid'])}; insurers {pc(t['insurer'])}, chain-ladder {pc(t['chain_ladder_case'])}"],
        ["Outcomes inside the 90% range", f"Mack {pc(a['mack_case'])}, bootstrap {pc(a['bootstrap'])}, RASSID {pc(a['rassid_frozen'])}: **below its own promise**"],
        ["After a repair made with hindsight", f"{pc(a['rassid_rolling'])} over ten dates, {pc(b['rassid_rolling'])} at the last one"],
        ["Published results reproduced", f"Mack on {check['Mack Paid']['within_2_points']} of 200 triangles, bootstrap on {check['ODP']['within_2_points']}"],
        ["Neural network benchmark (not blind)", f"average error {pc(mean['RASSID panel model'], 1)}, DeepTriangle {pc(mean['DeepTriangle, as published'], 1)}"],
    ]
    fr = lambda x: x.replace(".", ",").replace("%", " %")  # noqa: E731
    french = [
        ["Erreur face au chain-ladder, dix inventaires", fr(f"{s['rassid']:.2f} (95% : {ci['rassid'][0]:.2f} à {ci['rassid'][1]:.2f}) ; provisions des assureurs {s['insurer']:.2f}")],
        ["Même mesure au 31 décembre 2007, données toutes nouvelles", fr(f"{last.relative_error['rassid']:.2f} ; assureurs {last.relative_error['insurer']:.2f}")],
        ["Écart habituel avec la provision nécessaire", fr(f"{pc(t['rassid'])} ; assureurs {pc(t['insurer'])}, chain-ladder {pc(t['chain_ladder_case'])}")],
        ["Résultats dans la fourchette à 90 %", fr(f"Mack {pc(a['mack_case'])}, bootstrap {pc(a['bootstrap'])}, RASSID {pc(a['rassid_frozen'])}") + " : **moins que promis**"],
        ["Après une correction faite a posteriori", fr(f"{pc(a['rassid_rolling'])} sur dix dates, {pc(b['rassid_rolling'])} à la dernière")],
        ["Résultats publiés reproduits", f"Mack sur {check['Mack Paid']['within_2_points']} triangles sur 200, bootstrap sur {check['ODP']['within_2_points']}"],
        ["Face à un réseau de neurones (test non aveugle)", fr(f"erreur moyenne {pc(mean['RASSID panel model'], 1)}, DeepTriangle {pc(mean['DeepTriangle, as published'], 1)}")],
    ]
    for name, head, rows in (("README.md", ["Question", "Result"], english), ("README.fr.md", ["Question", "Résultat"], french)):
        path = ROOT / name
        block = markdown(head, rows).replace("--:", "---")
        path.write_text(re.sub(r"<!-- results -->.*<!-- /results -->", lambda _, b=block: f"<!-- results -->\n{b}\n<!-- /results -->",
                               path.read_text(), flags=re.S))
