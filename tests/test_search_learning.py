from types import SimpleNamespace

import pytest

from benchmarks import search_holdout as panel
from benchmarks import search_learning as timing
from benchmarks import search_ranker as ranker


def session():
    rows = []
    for i, (ms, at) in enumerate([(15, 3), (None, 6), (17, 9), (10.05, 11), (10, 12)]):
        rows.append(
            {
                "seq": i,
                "at": at,
                "eligible": ms is not None,
                "median_ms": ms,
                "config_id": str(i),
                "parent": str(i - 1),
                "config": {"tile": i},
                "compile_ms": 1500,
            }
        )
    return {
        "rows": rows,
        "winner": "3",
        "wall": 14,
        "session": "s",
        "family": timing.MLP,
        "device": "gpu",
        "fold": "train",
        "context": {
            "family": timing.MLP,
            "workload": {"m": 80},
            "device": {
                "multiprocessor_count": 40,
                "total_memory": 2**30,
                "uuid": "private",
            },
            "tags": {"winner": "3"},
        },
    }


def test_search_curve_counts_cold_time_and_invalid_trials():
    s = session()
    c = timing.curve(s)
    assert c["winner_seen_s"] == c["within_1_s"] == 11
    assert c["within_0_trial"] == 5 and c["within_1_trial"] == 4
    assert c["regret_2s"] is None and c["regret_10s"] == 0.5
    assert c["compile_s"] == 7.5
    s["rows"] = s["rows"][1:2]
    assert timing.curve(s) is None
    assert list(ranker.utility(s)) == [0.0]


def test_negative_trials_and_predecision_features():
    s = session()
    pairs = list(ranker.pairs(s))
    assert [p["y"] for p in pairs] == [0, 1, 0]
    assert pairs[0]["eligible"] is False
    assert pairs[1]["x"]["delta.tile"] == 1
    assert pairs[1]["x"]["parent.tile"] == 2
    assert pairs[1]["x"]["rows_per_sm"] == 2
    assert all(
        not any(tag in k for tag in ("winner", "uuid", "median", "seq", "trial"))
        for k in pairs[1]["x"]
    )
    assert list(ranker.utility(s)) == pytest.approx(
        [10 / 15, 0, 10 / 17, 10 / 10.05, 1]
    )


def test_strict_cutoff_and_replay():
    rows = [
        {"ms": t["median_ms"], "eligible": t["eligible"], "at": t["at"]}
        for t in session()["rows"]
    ]
    assert panel.best_before(rows, 2) is None
    assert panel.best_before(rows, 11)["ms"] == 10.05
    groups = [
        [{"arm": x, "ms": 11 if x == "A" else 10, "eligible": True} for x in "ABBABAAB"]
        for _ in range(4)
    ]
    assert panel.replay_summary(groups)["result"] == "learned"
    groups[0] = [dict(r, ms=8 if r["arm"] == "A" else 10) for r in groups[0]]
    assert panel.replay_summary(groups)["result"] == "inconclusive"
    groups[0][0]["eligible"] = False
    assert panel.replay_summary(groups)["result"] == "unstable"


@pytest.mark.parametrize("classifier", [True, False])
def test_exported_tree_matches_trainer(classifier):
    pytest.importorskip("sklearn")
    examples = [{"x": {"width": float(i)}, "y": int(i > 40)} for i in range(100)]
    model = ranker.fit(examples, classifier)
    assert ranker.predict(model, examples[0]["x"]) < ranker.predict(
        model, examples[-1]["x"]
    )


def test_rerank_before_evaluation_preserves_parent():
    def propose(adapter, history, rng, limit):
        return [SimpleNamespace(config=i, parent_config_id="q") for i in range(limit)]

    history = SimpleNamespace(successful=[SimpleNamespace(config_id="q", config=3)])
    scorer = SimpleNamespace(score=lambda c, p: -abs(c - p))
    guided = panel.Guided(SimpleNamespace(propose=propose), scorer)
    assert guided.propose(None, history, None, 1)[0].config == 3
