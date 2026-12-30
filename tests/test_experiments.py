import numpy as np
import pandas as pd
import pytest

from stock_agent.research.experiments import Policy, masks, resolve, simulate
from stock_agent.tools.entries import EntryPlan


def test_research_tool_exposes_plan_on_selected_setup(monkeypatch):
    from stock_agent.tools import strategies
    levels = {"triggered":True, "side":"LONG", "entry":100, "stop_loss":95, "target":110}
    monkeypatch.setattr(strategies, "fetch_history_df", lambda *args, **kwargs: None)
    monkeypatch.setattr(strategies, "completed_daily_bars", lambda *args: None)
    monkeypatch.setattr(strategies, "get_fundamentals", lambda *args: {})
    monkeypatch.setattr(strategies, "fetch_stock_news", lambda *args, **kwargs: {})
    monkeypatch.setattr(strategies, "evaluate_three_strategies_df",
                        lambda *args, **kwargs: {"strategies":[levels], "best_setup":levels})
    result = strategies.evaluate_trading_strategies("TCS.NS")
    assert result["best_setup"]["entry_plan"] == EntryPlan(100,95,110,17).describe()


@pytest.mark.parametrize("side,stop,target", [("LONG",95,110), ("SHORT",105,90)])
def test_post_cost_boundaries(side, stop, target):
    plan = EntryPlan(100,stop,target,17,side)
    low, high = plan.bounds()
    assert plan.check(low)[0] == plan.check(high)[0] == "FILLED"
    assert plan.check(low-.001)[0] != "FILLED"
    assert plan.check(high+.001)[0] != "FILLED"
    assert plan.check(100,session=2)==("EXPIRED",None)
    assert plan.check(stop)[0]=="BARRIER"
    on_boundary = high if side=="LONG" else low
    assert plan.check(on_boundary)[1] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        plan.check(np.nan)


def test_gross_qualifying_entry_can_fail_after_costs():
    assert EntryPlan(100,96,106,0).check(100)[0] == "FILLED"
    assert EntryPlan(100,96,106,5).check(100)[0] == "LOW_RR"


def test_runner_defers_stop_changes_and_does_not_cap_profit():
    arrays = ([100,115,106],[112,116,109],[97,112,101],[110,115,105])
    atr = np.array([2.,5.,4.])
    plan = EntryPlan(100,95,110,5)
    assert resolve(arrays,atr,0,2,plan,Policy("t"))[:3] == (0,110,"TP")
    # Session one's high sets 106 for session two. A later ATR spike cannot loosen it.
    assert resolve(arrays,atr,0,2,plan,Policy("t",63,True)) == (2,106,"TRAIL",106)
    arrays[0][2] = 101
    assert resolve(arrays,atr,0,2,plan,Policy("t",63,True)) == (2,101,"TRAIL",106)


def test_entry_cancel_does_not_block_subsequent_signal():
    arrays = ([100,103,100],[100,104,115],[99,100,96],[100,102,111])
    rows = [dict(idx=i,signal=str(i),reference=100,stop=95,target=110,branch="test") for i in (0,1)]
    fills, log = simulate(arrays,[1]*3,rows,Policy("test"),1,2,5)
    assert [r["status"] for r in log] == ["GAP","FILLED"]
    assert len(fills)==1 and fills[0]["a"]==2


def test_lagged_weekly_and_sector_features_do_not_look_ahead():
    dates = pd.bdate_range("2020-01-01", periods=420)
    c = np.arange(len(dates),dtype=float)+100
    df = pd.DataFrame(dict(Open=c,High=c+.25,Low=c-.25,Close=c,Volume=1000.), index=dates)
    sector = pd.Series(100.,index=dates)
    benchmark = pd.DataFrame({"Close":sector})
    k = 362
    def compute(prices):
        return masks(prices,benchmark,sector,np.zeros(len(prices),dtype=bool))
    before = compute(df.iloc[:k])
    df.iloc[k:,:4] *= .05
    pd.testing.assert_frame_equal(before,compute(df).iloc[:k])
    assert before.Weekly.iloc[-1] and before.Donchian.iloc[-1] and before.SectorRS.iloc[-1]
    sector.iloc[k-64] = np.nan
    assert not compute(df).SectorRS.iloc[k-1]
