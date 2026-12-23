from dataclasses import asdict
from copy import deepcopy

import pytest

from benchmarks import packed_tuning_swaps as swaps
from benchmarks import tuning_regression as panel
from rtx.autotune.core import stable_id


def test_swaps_preserve_attention_and_affinity():
    arms = {name: {"winners": {f: {"config": {}, "id": f}
                                for f in (*swaps.FIXED, *swaps.SWAPS)}}
            for name in ("quick", "thorough")}
    for mix in (*swaps.INITIAL, *swaps.EXTRA):
        source = swaps.select(arms, mix)
        assert all(source[k] == "quick" for k in swaps.FIXED)
        assert "".join(source[f][0].upper() for f in swaps.SWAPS) == mix
    arms["thorough"]["winners"][swaps.FIXED[0]]["config"]["variant"] = 2
    with pytest.raises(ValueError, match="fixed family"):
        swaps.select(arms, "TTT")


def test_seed_only_shared_control(tmp_path):
    case = "moe512-skew"
    spec = panel.panel(0)[case]
    quick = tmp_path / "quick"
    key = "runtime_winners/mxfp8_recompute_mlp/gpu/plan.json"
    path = quick / "cache" / key
    path.parent.mkdir(parents=True)
    control = dict(family="mxfp8_recompute_mlp", config_id=stable_id({}), config={})
    panel.write(path, control)
    panel.write(quick / "cold.json", dict(case=case, schema=panel.SCHEMA,
                spec=asdict(spec), effort="quick", env={}))
    (quick / "cache" / "trials").touch()
    dest = tmp_path / "deeper"
    assert panel.seed_shared_control(case, spec, tmp_path, {}, dest) == control
    assert [p for p in dest.rglob("*") if p.is_file()] == [dest / key]
    panel.write(path, {**control, "config": {"changed": True}})
    with pytest.raises(ValueError, match="identity"):
        panel.seed_shared_control(case, spec, tmp_path, {}, dest)


def test_quick_is_an_incumbent_not_a_deeper_result():
    control = dict(config_id="old", config={"x": 1}, metadata=dict(
        tuning_evidence=dict(session_id="s1"), deployment_decision={}))
    candidate = deepcopy(control)
    with pytest.raises(ValueError, match="without a deeper search"):
        panel.check_control(control, candidate)
    candidate["metadata"]["tuning_evidence"]["session_id"] = "s2"
    panel.check_control(control, candidate)
    candidate["config_id"] = "new"
    with pytest.raises(ValueError, match="not qualified"):
        panel.check_control(control, candidate)
    candidate["metadata"]["deployment_decision"]["deployment_qualification"] = dict(
        promoted=True, incumbent={"x": 1})
    panel.check_control(control, candidate)
