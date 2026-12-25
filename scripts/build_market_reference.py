"""Rebuild data/reference from public US data. Run once; the two small results are kept in the repository.

- Treasury par yields on the last trading day of each year: US Treasury, through github.com/datasets/us-treasury-yield-curve.
- Yearly averages of the consumer price index, all items and medical care: Bureau of Labor Statistics, through the FRED-MD file of the
  Federal Reserve Bank of St. Louis (copy in github.com/geoluna/FactorModels). The all-items series was checked against
  github.com/datasets/cpi-us: largest yearly gap 0.05 index points from 1988 to 2016.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "reference"
CURVE = ("https://raw.githubusercontent.com/datasets/us-treasury-yield-curve/c61ffbc7a9451759fa050ea3f1d86c8a7f46f662/"
         "data/us-treasury-yield-curve.csv")
PRICES = "https://raw.githubusercontent.com/geoluna/FactorModels/c60dea4d3cc7619fd13142468dc495236fcf6f63/data/current.csv"


def read(url: str) -> pd.DataFrame:
    with urllib.request.urlopen(url, timeout=120) as reply:
        return pd.read_csv(io.BytesIO(reply.read()))


def main() -> None:
    curve = read(CURVE)
    curve["year"] = curve.date.str[:4].astype(int)
    last = curve[curve.year.between(1990, 2016)].sort_values("date").groupby("year").last()
    last[["date", "1yr", "2yr", "3yr", "5yr", "7yr", "10yr"]].to_csv(OUT / "treasury_year_end.csv")
    prices = read(PRICES)
    prices = prices[["sasdate", "CPIAUCSL", "CPIMEDSL"]]
    prices = prices[prices.sasdate.astype(str).str.contains("/")]
    prices["year"] = pd.to_datetime(prices.sasdate).dt.year
    yearly = prices.astype({"CPIAUCSL": float, "CPIMEDSL": float}).groupby("year")[["CPIAUCSL", "CPIMEDSL"]].mean()
    yearly.loc[1987:2016].rename(columns={"CPIAUCSL": "all_items", "CPIMEDSL": "medical_care"}).round(3).to_csv(OUT / "price_index.csv")


if __name__ == "__main__":
    main()
