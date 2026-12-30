"""Command-line runner for the v0.3.2 comparisons, separate from the v0.3.1 report."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import candidates, checks, experiments
from .candidates import OUT, PREVIOUS


def render():
    columns = ["ticker","policy","window","scenario","total","drawdown","exposure",
               "profit_factor","trades","profitable","sharpe","cagr","expectancy"]
    combined = pd.concat([pd.read_csv(folder/"comparison.csv",usecols=columns)
                          for folder in (PREVIOUS,OUT)], ignore_index=True)
    template = Path(__file__).with_name("comparison.html").read_text(encoding="utf8")
    payload = combined[columns].to_json(orient="records").replace("</", "<\\/")
    (OUT/"index.html").write_text(template.replace("@ROWS@",payload),encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true",help="Fetch missing sector histories")
    parser.add_argument("--reuse-triggers", action="store_true",help="Reuse saved individual strategy triggers")
    args = parser.parse_args()
    if args.download:
        candidates.download_sectors()
    if not args.reuse_triggers:
        candidates.build()
    experiments.run()
    checks.check()
    render()
    print((OUT/"index.html").resolve())


if __name__=="__main__":
    main()
