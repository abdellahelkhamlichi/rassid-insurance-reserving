"""Two-page reserve report: one page for the finance director, one for the actuary. English or French."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from rassid import cashflows, inflation
from rassid.config import settings

INK, MUTE, RULE, GREEN, PALE = (HexColor(c) for c in ("#14201c", "#53615c", "#c6cfca", "#17664f", "#dfeae5"))
WIDTH = A4[0] - 40 * mm

TEXT = {
    "en": {
        "lines": {"ppauto": "Private passenger auto", "comauto": "Commercial auto", "wkcomp": "Workers' compensation",
                  "othliab": "Other liability", "medmal": "Medical malpractice", "prodliab": "Products liability"},
        "title": "Reserve report", "who": "{line}, insurer {code}, 31 December {year}",
        "set_aside": "Set aside {x}",
        "lead": "This is what the claims of the last ten years should still cost, before discounting. The 90% range runs from {low} to "
                "{high}. In our tests on real insurers, {kept} of outcomes fell inside such ranges.",
        "booked": "The insurer had booked {x}, {gap}.", "above": "{p} more than this estimate", "below": "{p} less than this estimate",
        "same": "about the same amount", "prices": "If prices rise faster than before", "scenario": "Scenario",
        "extra": "Extra cost", "new": "Reserve",
        "names": {"neutral": "Same inflation as in the past", "shock_then_calm": "Shock: +5, +4, +2 points, then calm",
                  "lasting_drift": "Lasting: +2 points every year", "disinflation": "Lower: -1 point every year"},
        "ifrs": "In the accounts (IFRS 17, liability for incurred claims)", "nominal": "Expected payments, undiscounted",
        "discount": "Effect of discounting (Treasury yields of that day)", "ra": "Risk adjustment, {p} confidence level",
        "total": "Liability for incurred claims", "actuary": "For the actuary", "method": "Method", "reserve": "Reserve",
        "gap": "Against RASSID", "methods": {
            "rassid": "RASSID panel model", "chain_ladder_case": "Chain-ladder, paid + case", "chain_ladder_paid": "Chain-ladder, paid",
            "bornhuetter_ferguson": "Bornhuetter-Ferguson", "cape_cod_case": "Cape Cod, pooled", "insurer": "Insurer's booked reserve"},
        "flows": "Expected payments by year", "year": "Accident year", "premium": "Premium", "paid": "Paid to date",
        "final": "Final cost", "ratio": "Loss ratio", "warnings": "Warnings", "none": "No warning on this triangle.",
        "far": "Paid and case chain-ladder differ by {p}. Above {limit}, reserves were about twice as far off in our tests.",
        "fast": "Claims look paid faster than before, or case reserves thinner: paid chain-ladder tends to be too high.",
        "slow": "Claims look paid more slowly than before, or case reserves more prudent: paid chain-ladder tends to be too low.",
        "drift": "The last two calendar years do not follow the usual development.",
        "after": "What happened since", "truth": "Ten years after each accident year, the reserve really needed was known: {x}. "
                 "RASSID was {a} away, the insurer {b}.",
        "foot": "Real data from US statutory filings, net of reinsurance; insurers are shown by code. Teaching and research use only.",
    },
    "fr": {
        "lines": {"ppauto": "Automobile des particuliers", "comauto": "Automobile des entreprises", "wkcomp": "Accidents du travail",
                  "othliab": "Responsabilité civile générale", "medmal": "Responsabilité médicale", "prodliab": "Responsabilité produits"},
        "title": "Rapport de provisionnement", "who": "{line}, assureur {code}, 31 décembre {year}",
        "set_aside": "Mettre de côté {x}",
        "lead": "C'est ce que devraient encore coûter les sinistres des dix dernières années, avant actualisation. La fourchette à 90 % "
                "va de {low} à {high}. Dans nos tests sur de vrais assureurs, {kept} des résultats y sont tombés.",
        "booked": "L'assureur avait comptabilisé {x}, soit {gap}.", "above": "{p} de plus que cette estimation",
        "below": "{p} de moins que cette estimation", "same": "à peu près le même montant",
        "prices": "Si les prix montent plus vite qu'avant", "scenario": "Scénario", "extra": "Surcoût", "new": "Provision",
        "names": {"neutral": "Même inflation que par le passé", "shock_then_calm": "Choc : +5, +4, +2 points, puis calme",
                  "lasting_drift": "Durable : +2 points chaque année", "disinflation": "Plus basse : -1 point chaque année"},
        "ifrs": "Dans les comptes (IFRS 17, passif au titre des sinistres survenus)", "nominal": "Paiements attendus, non actualisés",
        "discount": "Effet de l'actualisation (taux du Trésor américain du jour)", "ra": "Ajustement pour risque, niveau de confiance {p}",
        "total": "Passif au titre des sinistres survenus", "actuary": "Pour l'actuaire", "method": "Méthode", "reserve": "Provision",
        "gap": "Écart avec RASSID", "methods": {
            "rassid": "Modèle de panel RASSID", "chain_ladder_case": "Chain-ladder, charges",
            "chain_ladder_paid": "Chain-ladder, paiements",
            "bornhuetter_ferguson": "Bornhuetter-Ferguson", "cape_cod_case": "Cape Cod mutualisé",
            "insurer": "Provision comptabilisée par l'assureur"},
        "flows": "Paiements attendus par année", "year": "Survenance", "premium": "Primes", "paid": "Déjà payé", "final": "Coût final",
        "ratio": "S/P", "warnings": "Alertes", "none": "Aucune alerte sur ce triangle.",
        "far": "Les chain-ladder sur paiements et sur charges diffèrent de {p}. Au-delà de {limit}, les provisions étaient environ deux "
               "fois plus éloignées de la réalité dans nos tests.",
        "fast": "Les sinistres semblent réglés plus vite, ou les provisions dossier plus faibles : le chain-ladder sur paiements tend à "
                "surestimer.",
        "slow": "Les sinistres semblent réglés plus lentement, ou les provisions dossier plus prudentes : le chain-ladder sur paiements "
                "tend à sous-estimer.",
        "drift": "Les deux dernières années calendaires ne suivent pas le développement habituel.",
        "after": "Ce qui s'est passé ensuite", "truth": "Dix ans après chaque survenance, on connaît la provision vraiment nécessaire : "
                 "{x}. RASSID s'en écartait de {a}, l'assureur de {b}.",
        "foot": "Données réelles issues de déclarations réglementaires américaines, nettes de réassurance ; assureurs désignés "
                "par leur code. Usage pédagogique et de recherche.",
    },
}


@dataclass(frozen=True)
class Style:
    language: str

    def money(self, x: float) -> str:
        """Input in thousand dollars."""
        millions = x / 1000
        digits = 1 if abs(millions) < 100 else 0
        text = f"{millions:,.{digits}f}"
        return f"${text}m".replace("$-", "-$") if self.language == "en" else text.replace(",", "\u00a0").replace(".", ",") + "\u00a0M$"

    def percent(self, x: float, sign: bool = False) -> str:
        text = f"{100 * x:+.0f}" if sign else f"{100 * x:.0f}"
        return f"{text}%" if self.language == "en" else f"{text}\u00a0%"


def _paragraph(text: str, size: float = 10, color=INK, bold: bool = False, space: float = 6) -> Paragraph:
    font = "Helvetica-Bold" if bold else "Helvetica"
    return Paragraph(text, ParagraphStyle("x", fontName=font, fontSize=size, leading=size * 1.42, textColor=color, spaceAfter=space,
                                          alignment=TA_LEFT))


def _table(rows, widths, strong=(), size: float = 9.5) -> Table:
    style = [("FONT", (0, 0), (-1, -1), "Helvetica", size), ("TEXTCOLOR", (0, 0), (-1, -1), INK), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE), ("LEFTPADDING", (0, 0), (0, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 4),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    style += [("FONT", (0, r), (-1, r), "Helvetica-Bold", size) for r in strong]
    return Table(rows, colWidths=[w * WIDTH for w in widths], style=TableStyle(style), hAlign="LEFT")


def _range(case, say, st: Style) -> Drawing:
    """The 90% and 50% ranges, the estimate and the booked reserve on one scale."""
    top = 1.08 * max(case.q95, case.insurer)
    low = 0.92 * min(case.q5, case.insurer)
    at = lambda x: float((x - low) / (top - low) * WIDTH)  # noqa: E731
    d = Drawing(WIDTH, 74)
    d.add(Rect(at(case.q5), 32, at(case.q95) - at(case.q5), 14, fillColor=PALE, strokeColor=None))
    d.add(Rect(at(case.q25), 32, at(case.q75) - at(case.q25), 14, fillColor=GREEN, strokeColor=None, fillOpacity=0.45))
    d.add(Line(at(case.rassid), 27, at(case.rassid), 51, strokeColor=GREEN, strokeWidth=2.5))
    d.add(Line(at(case.insurer), 27, at(case.insurer), 51, strokeColor=INK, strokeWidth=1.5, strokeDashArray=[3, 2]))

    def label(x, y, text, color, bold=False):
        anchor = "start" if at(x) < 60 else "end" if at(x) > WIDTH - 60 else "middle"
        d.add(String(at(x), y, text, fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=8.5, fillColor=color, textAnchor=anchor))

    label(case.rassid, 57, f"RASSID {st.money(case.rassid)}", GREEN, True)
    label(case.insurer, 14, f"{say['methods']['insurer']} {st.money(case.insurer)}", INK)
    label(case.q5, 2 if abs(at(case.insurer) - at(case.q5)) < 170 else 14, st.money(case.q5), MUTE)
    label(case.q95, 2 if abs(at(case.insurer) - at(case.q95)) < 170 else 14, st.money(case.q95), MUTE)
    return d


def _bars(values, first_year: int, st: Style) -> Drawing:
    count, height = 10, 86
    step, top = WIDTH / count, max(values[:count])
    d = Drawing(WIDTH, height + 26)
    for k, v in enumerate(values[:count]):
        size = max(v, 0) / top * height
        d.add(Rect(k * step + 4, 14, step - 8, size, fillColor=GREEN, strokeColor=None))
        d.add(String(k * step + step / 2, 17 + size, st.money(v), fontName="Helvetica", fontSize=7.5, fillColor=INK, textAnchor="middle"))
        d.add(String(k * step + step / 2, 3, str(first_year + k), fontName="Helvetica", fontSize=8, fillColor=MUTE, textAnchor="middle"))
    return d


def render(case: pd.Series, years: pd.DataFrame, payments: np.ndarray, lic: dict, promise: float, limit: float, language: str,
           out: str) -> str:
    """Write the file. `case` is one row of cases.csv; amounts in thousand dollars."""
    say, st = TEXT[language], Style(language)
    gap = case.insurer / case.rassid - 1
    words = say["same"] if abs(gap) < 0.02 else say["above" if gap > 0 else "below"].format(p=st.percent(abs(gap)))
    base = inflation.past_inflation(case.line, int(case.valuation))
    total = payments.sum()
    page = [
        _paragraph(say["who"].format(line=say["lines"][case.line], code=int(case.code), year=int(case.valuation)), 10, MUTE),
        _paragraph(say["set_aside"].format(x=st.money(case.rassid)), 25, bold=True, space=10),
        _paragraph(say["lead"].format(low=st.money(case.q5), high=st.money(case.q95), kept=st.percent(promise)), 11, space=4),
        _paragraph(say["booked"].format(x=st.money(case.insurer), gap=words), 11, space=8), _range(case, say, st), Spacer(1, 12),
        _paragraph(say["prices"], 13, bold=True),
    ]
    rows = [[say["scenario"], say["extra"], say["new"]]]
    for name, excess in settings()["inflation"]["scenarios"].items():
        new = inflation.reprice(payments, excess, base).sum()
        rows.append([say["names"][name], st.percent(new / total - 1, sign=name != "neutral"), st.money(new)])
    page += [_table(rows, (0.56, 0.2, 0.24), strong=[0]), Spacer(1, 14), _paragraph(say["ifrs"], 13, bold=True),
             _table([[say["nominal"], st.money(lic["undiscounted"])], [say["discount"], st.money(lic["discounting"])],
                     [say["ra"].format(p=st.percent(lic["confidence_level"])), st.money(lic["risk_adjustment"])],
                     [say["total"], st.money(lic["total"])]], (0.76, 0.24), strong=[3]), PageBreak(),
             _paragraph(say["actuary"], 18, bold=True, space=8)]
    rows = [[say["method"], say["reserve"], say["gap"]]]
    for name, label in say["methods"].items():
        rows.append([label, st.money(case[name]), "" if name == "rassid" else st.percent(case[name] / case.rassid - 1, sign=True)])
    page += [_table(rows, (0.56, 0.22, 0.22), strong=[0, 1]), Spacer(1, 10), _paragraph(say["flows"], 13, bold=True),
             _bars(payments, int(case.valuation) + 1, st), Spacer(1, 8)]
    rows = [[say["year"], say["premium"], say["paid"], say["final"], say["reserve"], say["ratio"]]]
    rows += [[str(int(y.year)), st.money(y.premium), st.money(y.paid_to_date), st.money(y.rassid), st.money(y.rassid - y.paid_to_date),
              st.percent(y.rassid / y.premium)] for y in years.itertuples()]
    page += [_table(rows, (0.16, 0.17, 0.17, 0.17, 0.18, 0.15), strong=[0], size=8.8), Spacer(1, 10),
             _paragraph(say["warnings"], 13, bold=True)]
    alerts = []
    if abs(case.disagreement) > limit:
        alerts.append(say["far"].format(p=st.percent(abs(case.disagreement)), limit=st.percent(limit)))
    if abs(case.settlement_drift) > 1.96:
        alerts.append(say["fast" if case.settlement_drift > 0 else "slow"])
    if abs(case.calendar_drift) > 1.96:
        alerts.append(say["drift"])
    page += [_paragraph(text, 9.5, space=3) for text in alerts or [say["none"]]]
    miss = lambda name: st.percent(abs(case[name] / case.needed - 1))  # noqa: E731
    page += [Spacer(1, 6), _paragraph(say["after"], 13, bold=True),
             _paragraph(say["truth"].format(x=st.money(case.needed), a=miss("rassid"), b=miss("insurer")), 9.5)]

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTE)
        canvas.drawString(20 * mm, 12 * mm, say["foot"])
        canvas.setTitle(f"RASSID, {say['title']}")
        canvas.setAuthor("Abdellah El Khamlichi")

    margins = dict(leftMargin=20 * mm, rightMargin=20 * mm, topMargin=17 * mm, bottomMargin=20 * mm)
    SimpleDocTemplate(out, pagesize=A4, invariant=1, **margins).build(page, onFirstPage=footer, onLaterPages=footer)
    return out


def write(line: str, code: int | None, year: int, language: str, out: str) -> str:
    """Report on a real insurer, with what was known at that date only."""
    from rassid.backtest import History, predict_all
    from rassid.data.panel import load_panel
    from rassid.ifrs17.lic import liability
    from rassid.pipeline import EVIDENCE
    from rassid.service import cases

    table = cases()
    table = table[(table.valuation == year) & (table.line == line)]
    if table.empty:
        raise SystemExit("no insurer in the test for this line and date")
    if code is None:                                           # a mid-sized insurer, so that nothing depends on a hand-picked case
        code = int(table.sort_values("size").iloc[len(table) // 2].code)
    if code not in table.code.to_numpy():
        raise SystemExit(f"insurer {code} is not in the test; choose among {table.code.tolist()}")
    case = table[table.code == code].iloc[0]
    history = History(load_panel("full"))
    predicted = predict_all(history, year)
    snap = history.at(year)[0]
    flows = cashflows.expected_payments(snap, predicted.rassid.to_numpy().reshape(snap.premium.shape))
    row = int(np.flatnonzero((snap.insurers.line == line) & (snap.insurers.code == code))[0])
    levels = [0.05, 0.25, 0.5, 0.75, 0.95]
    q = np.interp((np.arange(100) + 0.5) / 100, levels, [case[f"q{100 * p:.0f}"] for p in levels])
    lic = liability(flows[row], q, year).to_dict()
    kept = pd.read_csv(EVIDENCE / "interval_summary.csv", index_col="method").inside_90["rassid_rolling"]
    limit = json.loads((EVIDENCE / "warnings_real.json").read_text())["disagreement_limits"][2]
    years = predicted[(predicted.line == line) & (predicted.code == code)]
    return render(case, years, flows[row].sum(0), lic, float(kept), limit, language, out)

