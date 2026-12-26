"""Check mixed branch identities and the E128 prefill evidence."""

import pytest
from torch import nn

from benchmarks import report_e128_experts as report

task = report.task
audit = report.audit


def model(mx):
    net = nn.Module()
    net.layers = nn.ModuleList()
    net.embed_tokens = nn.Embedding(3, 4)
    net.lm_head = nn.Linear(4, 3, bias=False)
    net.lm_head.weight = net.embed_tokens.weight
    for _ in range(4):
        layer = nn.Module()
        net.layers.append(layer)
        layer.self_attn = nn.Module()
        for k in task.projections.ROLES:
            setattr(layer.self_attn, k, nn.Identity())
        layer.mlp = nn.Module()
        if mx:
            bank = layer.mlp
            bank.plans = {}
            bank.keys = {}
            bank.shared = nn.Identity()
        else:
            bank = layer.mlp.moe = nn.Module()
            bank._plans = {}
            bank._shared_plans = {}
            bank.shared = nn.ModuleList([nn.Identity()])
        bank.router = nn.Identity()
        bank.routed = nn.Module()
        bank.routed.e = 128
    return net.eval()


@pytest.mark.parametrize("name", task.CASES)
def test_swaps_only_requested_modules(name):
    nv, mx = model(False), model(True)
    net = task.compose(nv, mx, name)
    assert net.lm_head.weight is net.embed_tokens.weight
    for i, layer in enumerate(net.layers):
        n, m = nv.layers[i], mx.layers[i]
        assert layer.self_attn.out_proj is (m if name == "mx" else n).self_attn.out_proj
        q = name == "mx" or (i == 3 and name in {"last_qkv", "shared_qkv"})
        assert layer.self_attn.qkv_proj is (m if q else n).self_attn.qkv_proj
        if (
            name in {"shared", "shared_qkv", "routed"}
            or name == "last_shared"
            and i == 3
        ):
            assert layer.mlp.router is n.mlp.moe.router
            use_shared = name != "routed"
            assert layer.mlp.routed is (
                n.mlp.moe.routed if use_shared else m.mlp.routed
            )
            assert layer.mlp.shared is (
                m.mlp.shared if use_shared else n.mlp.moe.shared[0]
            )
        else:
            both = (
                name in {"mx", "experts"}
                or (name == "first" and i == 0)
                or (name in {"last", "last_qkv"} and i == 3)
            )
            assert layer.mlp is (m if both else n).mlp


@pytest.mark.parametrize(
    "field", ["checked", "layout", "bytes", "plans", "control", "time"]
)
def test_reject_broken_evidence(field):
    old = audit.load(task.projections.DEST / "timing0.json")
    projections = audit.load(task.projections.ROOT / "quality0.json")
    doc = audit.load(task.ROOT / "quality0.json")
    assert len(report.check_quality(doc, old, projections)) == 50
    modes = doc["modes"]
    if field == "checked":
        doc["checked"].pop()
    elif field == "layout":
        modes["shared"]["layout"] = "RRRR"
    elif field == "bytes":
        modes["shared_qkv"]["bytes"] += 1
    elif field == "plans":
        modes["nv"]["plans"] = {}
    elif field == "control":
        doc["captures"]["4096"]["mx"]["loss"] += 0.001
    else:
        modes["last"]["calls"][0]["warm_s"] = -1
    with pytest.raises(AssertionError):
        report.check_quality(doc, old, projections)


def test_gain_direction_and_interactions():
    doc = audit.load(task.ROOT / "quality1.json")
    projections = audit.load(task.projections.ROOT / "quality1.json")
    row = doc["captures"]["8192"]
    for key, value in {
        "nv": 0.8,
        "mx": 0.6,
        "experts": 0.69,
        "routed": 0.73,
        "shared": 0.78,
        "shared_qkv": 0.72,
    }.items():
        row[key]["loss"] = value
    projections["captures"]["8192"]["qkv"]["loss"] = 0.77
    result = next(r for r in report.effects(doc, projections) if r["tokens"] == 8192)
    assert result["experts_percent"] == pytest.approx(55)
    assert result["shared_routed_interaction"] == pytest.approx(0.02)
    assert result["shared_qkv_interaction"] == pytest.approx(0.03)
    row["mx"]["loss"] = row["nv"]["loss"]
    assert all(
        r["experts_percent"] is None
        for r in report.effects(doc, projections)
        if r["tokens"] == 8192
    )


def test_chart_has_all_labels():
    assert tuple(report.LABELS) == task.CASES
    assert len(set(report.PALETTE)) == len(task.CASES)


@pytest.mark.parametrize("i", [0, 1])
def test_direct_timings_cover_declared_cases(i):
    path = task.ROOT / f"quality{i}.json"
    timing = audit.load(task.ROOT / f"mx{i}.json")
    args = ("mx", audit.digest(path), i)
    rows = audit.compare(timing, *args, runner=task)
    assert len(rows) == len(task.DIRECT) * len(audit.TOKENS)
    assert {row["mode"] for row in rows} == set(task.DIRECT)
    timing["timings"][-1] = timing["timings"][0]
    with pytest.raises(AssertionError):
        audit.compare(timing, *args, runner=task)
