import json
import sqlite3

import pytest

from benchmarks.index_interactions import SCHEMA
from benchmarks.rank_mutations import mine, read_passes
from benchmarks.reverse_ablation import cube, patch_config, propose, score


def test_within_triple_find_pair_and_compare_to_all_singles():
    plan = {
        "edits": [["x", 1], ["y", 1], ["z", 1]],
        "ids": list("abcdefgh"),
        "configs": {k: {"field": i} for i, k in enumerate("abcdefgh")},
    }
    times = dict(zip(plan["ids"], [10, 9, 8, 6, 6.01, 6.1, 5.7, 5.69], strict=True))
    items = {r["mask"]: r for r in mine(plan, [times, times])}
    assert set(items) == {3, 5, 6, 7}
    assert min(items[3]["subset"]) > 1.3 and not items[3]["strict"]
    assert items[6]["strict"] and not items[7]["strict"]
    assert items[6]["interaction_ms"] == pytest.approx(5.7 - 8 - 6.01 + 10)
    assert items[7]["interaction_ms"] == pytest.approx(
        5.69 - 5.7 - 6.1 - 6 + 6.01 + 8 + 9 - 10
    )
    plan["extra"] = {"local_winner": "w"}
    assert not any(r["strict"] for r in mine(plan, [{**times, "w": 5.65}] * 2))


def test_two_pass_threshold_and_alias():
    times = {"a": 10, "b": 8, "c": 9, "d": 7}
    assert not score({"ids": list("abcd")}, [times, {**times, "d": 8.1}])["passed"]
    for ids in (["a", "b", "a", "d"], ["a", None, "c", "d"]):
        value = score({"ids": ids}, [times, times])
        assert not value["complete"] and value["interaction_ms"] is None


def test_reject_incomplete_or_unreliable_data():
    records = [
        {"cid": x, "eligible": True, "outcome": {"status": "ok", "median_ms": 1.0}}
        for x in "abba"
    ]
    data = {"plan": {"configs": {"a": {}, "b": {}}}, "records": records}
    assert read_passes(data) == [{"a": 1.0, "b": 1.0}] * 2
    records[0]["eligible"] = False
    with pytest.raises(ValueError, match="timing"):
        read_passes(data)
    records.pop()
    with pytest.raises(ValueError, match="unbalanced"):
        read_passes(data)


def test_conditional_routing_and_round_trip():
    from rtx.autotune.routing import make_routing_adapter

    a = make_routing_adapter(4096, 32, 4, None)
    base = a.update_fn(a.initial_config, "metadata_backend", "torch")
    target = a.update_fn(
        a.update_fn(base, "metadata_backend", "cute"), "metadata_threads", 256
    )
    c = {
        "method": "winner",
        "group": "metadata",
        "parent": a.config_id(base),
        "base": a.serialize(base),
        "winner": a.config_id(target),
        "edits": {"metadata_threads": 256, "metadata_backend": "cute"},
    }
    plan, arms = cube(a, c)
    assert len(arms) == 4 and plan["ids"][0] == plan["ids"][2]
    assert plan["extra"]["512"] in arms
    with pytest.raises(ValueError, match="winner mismatch"):
        cube(a, {**c, "winner": "corrupt"})


def test_patching_does_not_mutate_original():
    class Adapter:
        serialize = deserialize = staticmethod(lambda x: x)

    base = {"nested": {"stages": 3}, "threads": 64}
    assert patch_config(
        Adapter(), base, [("recipe", {"nested.stages": 2, "threads": 128})]
    ) == {"nested": {"stages": 2}, "threads": 128}
    assert base == {"nested": {"stages": 3}, "threads": 64}


def test_only_train_winners_are_nominated():
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    for fold in ("train", "test", "validation"):
        db.execute(
            "insert into runs(run,device,fold,spec) values(?, '5090-1',?, '{}')",
            (fold, fold),
        )
        db.execute(
            """insert into searches(run,session,family,winner,context,confirmation)
                   values(?,?,'balanced_routing','w','{}','{}')""",
            (fold, fold),
        )
        for i, cid in enumerate(("p", "w")):
            db.execute(
                """insert into trials(session,config_id,config,eligible,median_ms)
                    values(?,?,?,1,?)""",
                (
                    fold,
                    cid,
                    json.dumps(
                        {
                            "quota_threads": 128 * (i + 1),
                            "quota_cache_items": 4 * (i + 1),
                        }
                    ),
                    2 - i,
                ),
            )
    assert [c["run"] for c in propose(db)] == ["train"]


def test_omitted_routing_defaults_remain_edits():
    from benchmarks.reverse_ablation import routing_fields

    a = routing_fields({"flat_column_shards_backward": 8, "flat_row_backend": "warp"})
    b = routing_fields({})
    assert {k: v for k, v in b.items() if a[k] != v} == {
        "flat_column_shards_backward": 0,
        "flat_row_backend": "cta",
    }


def test_acceptance_includes_local_winner_and_all_passes():
    plan = {"ids": list("abcd"), "extra": {"local_winner": "w"}}
    times = {"a": 110, "b": 105, "c": 115, "d": 100, "w": 101.5}
    assert score(plan, [times, times])["passed"]
    assert not score(plan, [times, times])["strong"]
    for passes in ([times], [times, {**times, "w": 101.49}]):
        assert not score(plan, passes)["passed"]
        assert not next(
            mine(
                {
                    **plan,
                    "edits": [["a", 1], ["b", 1]],
                    "configs": {k: {} for k in times},
                },
                passes,
            )
        )["strict"]
    assert not score({"ids": list("abad")}, [times, times])["passed"]
