from stock_agent.research.learning import FEATURES, SPLITS, TRAIN, UNSEEN, SYMBOLS, logits, evaluate
import numpy as np
import pandas as pd


def test_disjoint_data():
    assert len(set(TRAIN + UNSEEN + list(SYMBOLS))) == 44
    assert SPLITS["train"][1] < SPLITS["cal"][0] < SPLITS["cal"][1] < SPLITS["test"][0]
    assert not {"exit", "net", "label", "opening", "fill_rr"}.intersection(FEATURES)
    assert np.isfinite(logits([0, .5, 1])).all()


def test_threshold_metrics(monkeypatch, tmp_path):
    from stock_agent.research import learning
    monkeypatch.setattr(learning, "OUT", tmp_path)
    d = pd.DataFrame(dict(cohort=["unseen"]*2,policy="EMA_fixed",label=[0,1],net=[-.02,.04]))
    for m in ["base", *learning.MODELS, *[x+"_cal" for x in learning.MODELS]]:
        d[m] = [.1,.6]
    evaluate(d,tmp_path)
    rows = pd.read_csv(tmp_path/"scores.csv")
    assert rows.accepted.tolist() == [2,1,0]*7
    assert np.isclose(rows.brier.iloc[0],.085)
    assert np.isclose(rows.mean_net.iloc[1],.04)
    assert np.isnan(rows.mean_net.iloc[2])
