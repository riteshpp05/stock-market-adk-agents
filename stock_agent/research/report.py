"""Create a self-contained offline scorecard with fixed, reproducible scenarios."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .history import OUT, SYMBOLS
from .replay import POLICIES

NAMES = ["Buy & hold", "v0.2 SMA / RSI", "All setups", "ML ≥ 58%", "ML ≥ 62%"]
COLORS = ["#176963", "#4b62b0", "#b36521", "#942d58", "#676d75"]


def curve(frame, ticker):
    paths = []
    values = frame[[f"{ticker}_{p}" for p in POLICIES]].dropna()
    low, high = math.log(min(1, values.min().min())), math.log(max(1, values.max().max()))

    def y(v):
        return 145 - 134*(math.log(v)-low)/(high-low)

    for color, (_, col) in zip(COLORS, values.items()):
        points = " ".join(f"{8+420*i/(len(col)-1):.1f},{y(v):.1f}" for i,v in enumerate(col))
        paths.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.5"/>')
    return f"""<figure><b>{ticker}</b><svg viewBox="0 0 440 173" role="img" aria-label="{ticker} growth of one unit">
    <path d="M8 {y(1)}H428" stroke="#8b969a" stroke-dasharray="3,4"/>{''.join(paths)}
    <text x="8" y="166">2020</text><text text-anchor="end" x="428" y="166">Dec 2026</text>
    </svg><small>Range {values.min().min():.2f}× to {values.max().max():.2f}×</small></figure>"""


def calibration():
    cells = []
    for r in pd.read_csv(OUT/"calibration.csv").itertuples():
        x = 42 + 248*r.mean_probability
        cells.append(f'<line x1="{x}" y1="{271-248*r.tp_low}" x2="{x}" y2="{271-248*r.tp_high}" stroke="#942d58"/>'
                     f'<circle cx="{x}" cy="{271-248*r.tp_rate}" r="5" fill="#942d58"><title>'
                     f'{r.n} trades, forecast {r.mean_probability:.1%}, observed {r.tp_rate:.1%}</title></circle>')
    return f"""<svg viewBox="0 0 320 314" role="img" aria-label="Reliability plot">
    <path d="M42 23V271H290" fill="none" stroke="#647777"/>
    <path d="M42 271L290 23" stroke="#176963" stroke-dasharray="4,4"/>
    <text x="6" y="16">Observed hit rate</text><text x="3" y="35">100%</text>
    <text x="18" y="274">0%</text><text x="252" y="287">100%</text>
    <text x="96" y="306">Estimated probability</text>{''.join(cells)}</svg>"""


def render():
    data = pd.read_csv(OUT/"comparison.csv")
    local = data.query('scenario == "local" and window == "full"')
    ranks = local.pivot(index="ticker", columns="policy", values="total")
    leaders = (ranks.idxmax(axis=1) == "Hold").sum()
    ml = local[local.policy == "ML58"].sum(numeric_only=True)
    summary = (f"Buy-and-hold led {leaders} of {len(ranks)} full-period comparisons. "
               f"The 58% filter selected {int(ml.trades)} trades, with {int(ml.tp)} targets, "
               f"{int(ml.sl)} stops and {int(ml.timeout)} timeouts. Keep the model in paper testing.")
    attribution = pd.read_csv(OUT/"attribution.csv")
    overall = attribution.query('policy == "All" and group == "overall"').iloc[0]
    matched = attribution[attribution.group == "matched_0.58"].set_index("key")
    quality = (f"On {int(overall.scored)} comparable forecasts, the model’s Brier score was "
               f"{overall.brier:.3f} versus {overall.base_brier:.3f} for the training sample’s hit rate. "
               "Lower is better.")
    accepted = matched.loc["accepted"]
    selection = (f"Among {int(accepted.n)} matched forecasts at or above 58%, "
                 f"{int(accepted.tp)} hit target. The filter rejected {int(matched.loc['rejected','tp'])} target hits.")
    frame = pd.read_csv(OUT/"equity.csv")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    keys = ["ticker","policy","window","scenario","total","cagr","drawdown","exposure","trades",
            "profitable","profit_factor","tp","sl","timeout","expectancy","sharpe"]
    legend = "".join(f'<span style="color:{c}">● {n}</span>' for c,n in zip(COLORS,NAMES))
    page = (template.replace("@DATA@", data[keys].to_json(orient="records"))
            .replace("@SUMMARY@",summary).replace("@QUALITY@",quality).replace("@SELECTION@",selection)
            .replace("@NAMES@", json.dumps(dict(zip(POLICIES,NAMES))))
            .replace("@NAV@", "".join(curve(frame,t) for t in SYMBOLS))
            .replace("@CAL@", calibration()).replace("@LEGEND@",legend))
    (OUT/"index.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    render()
