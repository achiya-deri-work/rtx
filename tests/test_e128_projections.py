"""Placement, original controls, same-shape comparisons and paired timing audit."""

import pytest

from benchmarks import report_e128_projections as report

task = report.task


def test_precise_layer_roles():
    assert task.selection("nv") == []
    assert task.selection("qkv") == [(3, "qkv_proj")]
    assert task.selection("o") == [(3, "out_proj")]
    assert task.selection("last") == task.selection("qkv") + task.selection("o")
    assert task.selection("first") == [(0, "qkv_proj"), (0, "out_proj")]
    assert len(task.selection("attention")) == 8
    with pytest.raises(ValueError):
        task.selection("wrong")


def synthetic_quality():
    old = report.load(task.DEST / "timing0.json")
    net = {"meta": old["meta"], "captures": {}, "modes": {}}
    for name in task.CASES:
        ref = "mx" if name == "mx" else "nv"
        mode = old["modes"][ref]
        net["modes"][name] = {
            "selected": [list(v) for v in task.selection(name)],
            "plans": mode["plans"],
            "prepare_s": mode["prep_s"],
            "bytes": mode["bytes"] + int(name != ref),
            "calls": [dict(c, second_s=c["warm_s"]) for c in mode["calls"]],
        }
        for n, c in old["captures"].items():
            net["captures"].setdefault(n, {})[name] = dict(c[ref])
    return net, old


@pytest.mark.parametrize(
    "field",
    ["selected", "expert", "hash", "accuracy", "targets", "loss", "cost", "shape"],
)
def test_reject_wrong_control_and_mixed_records(field):
    net, old = synthetic_quality()
    assert len(report.check_quality(net, old)) == 35
    if field == "selected":
        net["modes"]["last"]["selected"].pop()
    elif field == "expert":
        net["modes"]["o"]["plans"] = []
    elif field == "cost":
        net["modes"]["qkv"]["calls"][0]["first_s"] = 0
    elif field == "shape":
        net["captures"]["128"].pop("qkv")
    else:
        net["captures"]["4096"]["mx"][field] = "x" * 64 if field == "hash" else 1
    with pytest.raises(AssertionError):
        report.check_quality(net, old)


def test_interaction_is_gain_beyond_additive_effects():
    net, _ = synthetic_quality()
    for group in net["captures"].values():
        for key, loss in (
            ("nv", 0.7),
            ("qkv", 0.68),
            ("o", 0.69),
            ("last", 0.65),
            ("mx", 0.6),
        ):
            group[key]["loss"] = loss
    for row in report.effects(net):
        assert row["interaction"] == pytest.approx(0.02)
        assert row["last_percent"] == pytest.approx(50)


@pytest.mark.parametrize("i", [0, 1])
def test_direct_mx_reference_has_correct_sign(i):
    def pair(n, k):
        samples = []
        for g, order in enumerate(task.base.profile.ORDERS):
            for letter in order:
                candidate = (letter == "B") ^ bool(i)
                samples.append(
                    {
                        "group": g,
                        "arm": k if candidate else "nv",
                        "us": 8 if candidate else 10,
                    }
                )
        stats = task.base.profile.stats
        return {
            "tokens": n,
            "other": k,
            "samples": samples,
            "nv_us": stats([10] * 16),
            "other_us": stats([8] * 16),
            "nv_speedup": 0.8,
            "groups": [0.8] * 4,
        }

    raw = {
        "quality": "source",
        "reference": "mx",
        "timings": [pair(n, k) for n in report.TOKENS for k in task.DIRECT],
    }
    rows = report.compare(raw, "mx", "source", i)
    assert len(rows) == 10
    assert all(row["speed"] == 1.25 and row["direction"] == "faster" for row in rows)
    with pytest.raises(ValueError):
        report.compare(raw, "mx", "source", 1 - i)
    with pytest.raises(AssertionError):
        report.compare(raw, "mx", "stale", i)
    raw["timings"].pop()
    with pytest.raises(AssertionError):
        report.compare(raw, "mx", "source", i)


def test_prepare_mixed_attention_projection_snapshot(tmp_path):
    import torch
    from torch import nn

    import rtx
    from rtx._frozen_eden import FrozenEden
    from rtx.experimental_eden_layers import EdenProjection

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")

    def linear():
        return nn.Linear(256, 256, device="cuda", bias=False, dtype=torch.bfloat16)

    def select(layer, name):
        return isinstance(layer, nn.Linear) and name.endswith(
            (".qkv_proj", ".out_proj")
        )

    net = nn.ModuleDict(
        {
            "block": nn.ModuleDict(
                {
                    "qkv_proj": EdenProjection(
                        linear().weight, gradient_policy="direct"
                    ),
                    "out_proj": linear(),
                }
            ),
            "readout": linear(),
        }
    )
    x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=3, max_seconds=20)
    with rtx.inference(cache_dir=tmp_path, policy=policy) as session:
        snapshot = session.prepare(
            net, config=rtx.MXFP8WeightOnlyConfig(), filter_fn=select
        )
        q = snapshot["block"]["qkv_proj"]
        o = snapshot["block"]["out_proj"]
        assert isinstance(q, FrozenEden) and isinstance(o, rtx.MXFP8Linear)
        assert (
            o.weight_mode == "prequantized" and type(snapshot["readout"]) is nn.Linear
        )
        assert net.training and type(net["block"]["out_proj"]) is nn.Linear
        y = o(q(x))
        assert torch.isfinite(y).all() and not torch.equal(y, o(q(-x)))
        for p in net.parameters():
            p.zero_()
        assert torch.equal(y, o(q(x)))
