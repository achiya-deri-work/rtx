"""Guard the matched E36 precision and gradient studies."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from benchmarks.eden_banks_cross import COMBINATIONS, make, validate
from benchmarks.profile_eden_bank_norms import Recorder, partition
from benchmarks.report_eden_bank_norms import compute, read
from benchmarks.report_eden_banks_cross import factorial, load

BASE = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/e36"
ROOT = BASE.with_name("e36_cross")


def test_precision_cells_and_effects():
    runs = load(BASE, ROOT)
    assert len(runs) == 36
    for case, (projection, policy) in COMBINATIONS.items():
        a = make(ROOT, "muon", case)
        assert a.projections == projection
        assert a.mlp_precision == ("mx" if policy == "mx" else "fixed")
        assert a.bank["fixed_weight_scale"] == (policy == "constant")
        assert a.batch * a.seq == 7680
    for scale in ("dynamic", "constant"):
        for row in factorial(runs, "muon", 711, scale):
            assert row["projection_mean"] + row["situ_mean"] == pytest.approx(
                row["joint"]
            )
            assert row["joint"] == pytest.approx(
                row["projection_at_mx"] + row["situ_at_mx"] + row["interaction"]
            )
    key = "muon", "situ_constant", 711
    for field in (
        "train_hash",
        "tokens_hash",
        "cross_driver",
        "projections",
        "bank_policy",
    ):
        bad = {**runs[key], field: "wrong"}
        with pytest.raises(ValueError):
            validate(bad, runs, *key)
    bad = deepcopy(runs[key])
    bad["experts"]["nv_fixed_weight_scale"] = False
    with pytest.raises(ValueError):
        validate(bad, runs, *key)
    bad = deepcopy(runs[key])
    bad["records"][0]["bank_ranges"]["gate"]["max"] *= 2
    with pytest.raises(ValueError):
        validate(bad, runs, *key)


def test_logical_gradient_energy():
    r = Recorder()
    r.names = [
        "embed_tokens.weight",
        "layers.2.self_attn.qkv_proj.weight",
        "layers.5.mlp.gate_up",
    ]
    grads = [
        torch.ones(1),
        torch.arange(1.0, 4.0).view(3, 1),
        torch.tensor([[[4.0], [5.0]], [[6.0], [7.0]]]),
    ]
    keys, views = partition(r.names, grads)
    assert keys == [
        (-1, "tied"),
        (2, "q"),
        (2, "k"),
        (2, "v"),
        (5, "expert_gate"),
        (5, "expert_up"),
    ]
    assert views[-2].flatten().tolist() == [4, 6]
    masters = [torch.nn.Parameter(torch.zeros_like(g)) for g in grads]
    for m, g in zip(masters, grads, strict=True):
        m.grad = g
    r.measure(masters, 1.0)
    pre, post, *pieces = r.rows[0].tolist()
    assert pre**2 == pytest.approx(141)
    assert post == pytest.approx(1.0)
    assert sum(x * x for x in pieces) == pytest.approx(141)
    with pytest.raises(ValueError):
        partition(["layers.1.unaccounted"], [torch.ones(1)])


@pytest.mark.parametrize("opt", ["muon", "adamw"])
@pytest.mark.parametrize("policy", ["mx", "constant"])
def test_gradients_reconcile(opt, policy):
    directory = ROOT / "norms" / opt / policy
    pre, post, groups = read(directory / "group.csv")
    check, after, depth = read(directory / "depth.csv")
    assert (pre == check).all() and (post == after).all()
    stats = list(compute(pre, post, groups, depth))
    total = next(r for r in stats if r["first"] == 501 and r["name"] == "all")
    assert total["mean_share_pct"] == pytest.approx(100)
    assert total["global_clip_pct"] == pytest.approx((pre[-100:] > 1).sum())
    with pytest.raises(ValueError):
        list(compute(pre, post, {**groups, "other": pre}, depth))


@pytest.mark.parametrize("gpu", [0, 1])
def test_equal_projection_screens(gpu):
    from benchmarks.report_eden_bank_projections import summarize

    data = json.loads((ROOT / f"xproj{gpu}.json").read_text())
    assert data["reverse"] == bool(gpu)
    results = list(summarize(data))
    assert len(results) == 12
    assert all(r["passed"] for r in results if r["plan"] == "search" and r["target"])
    assert [(r["layer"], r["phase"]) for r in results if r["passed"] is False] == [
        ("O", "backward")
    ]
    for row in data["rows"]:
        assert row["nv_gradient_errors"] == [[0.0, 0.0]] * 4
    data["rows"][0]["search"]["groups"][0].reverse()
    with pytest.raises(ValueError):
        list(summarize(data))
