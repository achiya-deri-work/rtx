"""Compare the streamed local trajectory to the full neighborhood oracle."""
from dataclasses import replace
import random
from types import SimpleNamespace

import pytest

from rtx.autotune.core import SearchHistory
from rtx.autotune.strategies import CoordinateLocalSearch
from tests.test_autotune_coverage import Config, adapter
from tests.test_mlp_moe_seed_coverage import _adapter


def _result(a, config, score=1):
    return SimpleNamespace(config=config, score=score, successful=True,
                           config_id=a.config_id(config))


def _expected(a, parent, excluded):
    return [(axis, value, config, a.config_id(config))
            for axis, value, config in a.neighbors(parent)
            if a.config_id(config) not in excluded and a.rejection(config) is None]


def test_ordered_search_stops_on_demand_and_respects_retry_and_resume():
    a = adapter()
    original = a.update_fn
    calls = []

    def count(parent, axis, value):
        calls.append((axis, value))
        return original(parent, axis, value)

    a.update_fn = count
    h = SearchHistory([_result(a, Config())])
    search = CoordinateLocalSearch()
    rng = random.Random(4)
    assert search.propose(a, h, rng, 1)[0].config == Config(a=1)
    assert calls == [("a.tile", 0), ("a.tile", 1)]
    h.observations.append(_result(a, Config(a=1), 2))
    h.excluded_config_ids.add(a.config_id(Config(a=2)))
    assert [p.config for p in search.propose(a, h, rng, 2)] == [Config(b=1), Config(b=2)]
    h.retryable_config_ids.add(a.config_id(Config(a=1)))
    assert CoordinateLocalSearch().propose(a, h, rng, 1)[0].config == Config(a=1)


def test_shuffle_uses_full_neighborhood_and_preserves_rng():
    a = adapter()
    h = SearchHistory([_result(a, Config())])
    rng, control = random.Random(17), random.Random(17)
    expected = list(a.neighbors(Config()))
    control.shuffle(expected)
    moves = CoordinateLocalSearch(shuffle_coordinates=True).propose(a, h, rng, 20)
    assert [p.config for p in moves] == [c for _, _, c in expected if not a.rejection(c)]
    assert rng.getstate() == control.getstate()


@pytest.mark.parametrize("prepared,phase", [(True, "train"), (False, "train"), (True, "forward")])
def test_mlp_active_axes_match_full_enumeration(monkeypatch, prepared, phase):
    a, _ = _adapter(monkeypatch, (2048, 512, 1536, 512), prepared=prepared, phase=phase)
    # Keep every axis including structural transitions. Bound the slow oracle.
    a.axes = {axis: (values[-1],) for axis, values in a.axes.items()}
    base = a.initial_config
    other = replace(base, gate_backend="prequant", recompute_backend="onchip")
    for parent in (base, other):
        expected = _expected(a, parent, set())
        assert expected
        assert list(a.ordered_local_moves(parent, set())) == expected
        excluded = {key for *_, key in expected[::2]}
        assert list(a.ordered_local_moves(parent, excluded)) == expected[1::2]
        assert list(a.ordered_local_moves(parent, set())) == expected
        assert not list(a.ordered_local_moves(parent, {x[-1] for x in expected}))


def test_prefix_is_bounded_and_dormant_parent_fields_do_not_alias(monkeypatch):
    a, _ = _adapter(monkeypatch, (2048, 512, 1536, 512))
    parent = a.initial_config
    other = replace(parent, down=replace(parent.down, mxfp8_stages=parent.down.mxfp8_stages + 1))
    assert a.config_id(parent) == a.config_id(other)
    a.axes = {"gate_backend": ("prequant",) * 513, "down_backend": ("onchip",)}
    for current in (parent, other, replace(parent)):
        assert list(a.ordered_local_moves(current, set())) == _expected(a, current, set())
        assert len(a._prefixes[id(current)][1]) == 512
    assert len(a._prefixes) == 2
    assert id(parent) not in a._prefixes


def test_replaced_adapter_rechecks_previously_rejected_moves(monkeypatch):
    a, _ = _adapter(monkeypatch, (2048, 512, 1536, 512))
    parent = a.initial_config
    blocked = replace(a, axes={"down_backend": ("onchip",)},
                      rejection_fn=lambda _: ("test", "unavailable"))
    assert not list(blocked.ordered_local_moves(parent, set()))
    assert blocked._prefixes[id(parent)][2]
    allowed = replace(blocked, rejection_fn=lambda _: None)
    assert not allowed._prefixes
    expected = _expected(allowed, parent, set())
    assert expected and list(allowed.ordered_local_moves(parent, set())) == expected
