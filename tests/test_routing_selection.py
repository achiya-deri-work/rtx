"""Flat routing controls on real adapters, with deterministic CPU-only timings."""

from dataclasses import replace

import pytest

from rtx.autotune import _opening
from rtx.autotune._hierarchy import reorder
from rtx.autotune._opening_features import ROUTE
from rtx.autotune.core import SearchHistory
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.routing import make_flat_effort_autotuner, make_routing_adapter
from rtx.autotune.store import JsonlTuningStore
from rtx.routing import _flat_cached_items
from tests.test_ffn_opening import DEVICE, POLICY


def setup(root, m=10752, e=32, k=2, *, real=None, enabled=True, trials=16):
    a = make_routing_adapter(
        m,
        e,
        k,
        lambda c: TrialOutcome(
            "ok", 1.0 if c.flat_row_backend == "warp_cached" else 2.0
        ),
        device=DEVICE,
        tags={"workload": {"real_tokens": m if real is None else real}},
    )
    policy = replace(
        POLICY,
        hierarchical_search=enabled,
        max_trials=trials,
        max_seconds=120,
        finalist_rounds=0,
        confirmation_repeats=0,
    )
    t = make_flat_effort_autotuner(a, JsonlTuningStore(root), policy)
    original = list(t.coverage_proposals)
    _opening.apply(t, policy)
    return a, t, original


def test_paired_ownership_preserves_directions_and_protects_controls(tmp_path):
    a, t, ordinary = setup(tmp_path)
    ordered = reorder(ROUTE, t.coverage_proposals, SearchHistory())
    assert [p.config for p in ordered[:3]] == [p.config for p in ordinary[:3]]
    probes = ordered[3:7]
    assert [p.metadata["probe"] for p in probes] == [
        "composition",
        "cached_backward",
        "cached_forward",
        "cached_joint",
    ]
    c, b, f, both = [p.config for p in probes]
    assert replace(b, backward=c.backward) == c and b.backward != c.backward
    assert replace(f, forward=c.forward) == c and f.forward != c.forward
    assert both == replace(f, backward=b.backward)
    assert probes[-1].parent_config_id == a.config_id(b)

    def items(v):
        return _flat_cached_items(
            10752,
            v.forward.threads,
            v.forward.column_groups,
            v.flat_column_shards_forward,
        )

    assert items(c) == items(f) > 0
    assert all(p.metadata["backend_role"] != "reserve" for p in ordered[:10])
    assert any(p.metadata["backend_role"] == "reserve" for p in ordered[10:])


@pytest.mark.parametrize(
    "m,e,k",
    [
        (10752, 32, 2),
        (6144, 32, 8),
        (7680, 60, 6),
        (7680, 96, 4),
        (13824, 32, 4),
        (1024, 16, 2),
    ],
)
def test_flat_portfolio_round_trip(tmp_path, m, e, k):
    a, t, _ = setup(tmp_path, m, e, k)
    assert t.backend_search
    seen = {a.config_id(a.initial_config)}
    for p in t.coverage_proposals:
        c = p.config
        assert not a.rejection(c) and a.config_id(c) not in seen
        seen.add(a.config_id(c))
        assert a.config_id(a.deserialize(a.serialize(c))) == a.config_id(c)


def test_padded_or_default_keep_original_search(tmp_path):
    _, t, ordinary = setup(tmp_path / "padded", real=10750)
    assert not t.backend_search and list(t.coverage_proposals) == ordinary
    _, t, _ = setup(tmp_path / "default", enabled=False)
    assert not t.backend_search and all(
        "backend_role" not in p.metadata for p in t.coverage_proposals
    )


def test_router_ownership_search_resumes_through_the_cap(tmp_path):
    def run(folder, trials):
        _, t, _ = setup(tmp_path / folder, trials=trials)
        t.tune()
        return list(t.store.records(t.adapter.context))

    full = run("full", 16)
    assert len(full) == 16
    assert sum("backend_role" in r["metadata"] for r in full) == 10
    assert [x["config_id"] for x in run("split", 8)] == [
        x["config_id"] for x in full[:8]
    ]
    assert [x["config_id"] for x in run("split", 16)] == [x["config_id"] for x in full]
