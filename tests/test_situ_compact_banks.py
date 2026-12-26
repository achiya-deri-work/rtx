"""Check E32 scan boundaries, interleaving, and archived phase eligibility."""

import json
from dataclasses import replace

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import report_situ_compact_banks as report
from rtx.kernels.situ_eden_peaks import Peaks
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_overlap import CompactScan
from rtx.kernels.situ_square_weights import SquareWeights


@pytest.mark.parametrize("tokens", [4096, 8192])
@pytest.mark.parametrize(
    "width,warps", [(1024, 8), (1024, 16), (512, 16), (2048, 8), (2048, 16)]
)
def test_scan_ranges(tokens, width, warps):
    op = CompactScan(
        SquareWeights(256, 512, True, True),
        SquareWeights(512, 128, False, True),
        Peaks(512, 128, 32 * 512, 0.5, True, True, 32),
        tokens,
        True,
        True,
        2048,
        WarpScatter(512, 4),
        width,
        warps,
    )
    assert op.x_groups * warps == tokens
    assert op.groups * warps * width == 32 * 512 * 128
    assert op.x_groups + 3 * op.groups <= op.first_count
    count = tokens * 512 // 4096
    total = count + 3 * op.tiles
    scatter, weights = [], []
    for b in range(total):
        a = b * count // total
        if (b + 1) * count // total != a:
            scatter.append(a)
        else:
            weights.append(b - a)
    assert scatter == list(range(count))
    assert weights == list(range(3 * op.tiles))
    with pytest.raises(ValueError):
        replace(op, tokens=16384)
    with pytest.raises(ValueError):
        replace(op, first_gate=False)
    with pytest.raises(ValueError):
        replace(op, tokens=8192, width=512, warps=8)


def test_group_clock_audit():
    doc = json.loads((report.ROOT / "layer0-0.json").read_text())
    rows = report.layer(doc, "compact", 0, 0)
    assert len(rows) == 6 and all(
        r["above_135"] == 0 for r in rows if r["base"] == "mx"
    )
    for key in ("prior", "mx"):
        data = doc["results"][key]
        data["groups"][0][0], data["groups"][0][1] = (
            data["groups"][0][1],
            data["groups"][0][0],
        )
        with pytest.raises(AssertionError):
            report.layer(doc, "compact", 0, 0)
        data["groups"][0][0], data["groups"][0][1] = (
            data["groups"][0][1],
            data["groups"][0][0],
        )
    doc["counts"]["prior"]["routed"] = 0
    with pytest.raises(AssertionError):
        report.layer(doc, "compact", 0, 0)


def test_compact_tuning_scope():
    from rtx.autotune.situ_experts import _space

    options = {
        "expanded_rows": 16384,
        "channels": 512,
        "routes": 4,
        "packed_x_bytes": 16384 * 512 * 9 // 16,
        "weight_bytes": 32 * 512 * 384 * 2,
        "rotation_size": 16,
        "square_weights": True,
        "scatter_eligible": True,
    }
    axes, plans = _space(512, 128, "hidden", **options)
    assert "compact_cta" in axes["overlap_scan"]
    (choice,) = [p for p in plans[:8] if p.overlap_scan == "compact_cta"]
    assert replace(choice, overlap_scan="gate_cta") in plans[:8]
    choice.plan(square_weights=True, rotation_size=16)
    for fixed, joint in ((True, True), (False, False)):
        with pytest.raises(ValueError, match="overlap_scan"):
            replace(choice, joint_scatter=joint).plan(
                square_weights=True, rotation_size=16, fixed_weight_scale=fixed
            )
    for alt in (
        {"routes": 8},
        {"expanded_rows": 32768},
        {"channels": 768},
        {"scatter_eligible": False},
        {"fixed_weight_scale": True},
    ):
        axes, plans = _space(512, 128, "hidden", **(options | alt))
        assert "compact_cta" not in axes.get("overlap_scan", ())
        assert not any(p.overlap_scan == "compact_cta" for p in plans)


@gpu
def test_compact_graph_replay():
    from rtx.experimental_situ_moe import _overlap_square

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.no_grad():
        data, _, inv, _ = report.trial.pair.inputs((32, 512, 4, 512, 128))
        args = (*data[:3], 0, 0, True, True, 2048, True, False, True, False, inv)
        _overlap_square(*args, compact=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = _overlap_square(*args, compact=True)
        for std in (0.0, 1e-25, 1.0, 0.02):
            for t in data[:3]:
                t.normal_(std=std)
            inv.copy_(torch.randperm(inv.numel(), device="cuda").view_as(inv))
            ref = _overlap_square(*args)
            for buf in out:
                buf.view(torch.uint8).fill_(165)
            graph.replay()
            assert len(out) == 14
            for a, b in zip(out, ref, strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        torch.library.opcheck(_overlap_square, (*args, True))
        with pytest.raises(ValueError, match="compact_cta"):
            _overlap_square(*args[:-1], None, True)


@gpu
def test_compact_first_hit(tmp_path):
    from rtx.autotune.situ_experts import tune_situ_experts

    data, ids, inv, _ = report.trial.pair.inputs((32, 512, 4, 512, 128))

    def tune():
        return tune_situ_experts(
            *data[:3],
            (ids, data[-1], inv),
            rotation_size=16,
            square_weights=True,
            route_gradient="hidden",
            output_dir=tmp_path,
            max_trials=8,
            time_budget_s=180,
        )

    before = torch.cuda.get_rng_state()
    first = tune()
    assert torch.equal(before, torch.cuda.get_rng_state())
    rows = [
        json.loads(line)
        for line in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    assert first.evaluated_trials == 8
    assert {"compact_cta", "gate_cta"} <= {
        r["config"]["overlap_scan"]
        for r in rows
        if r["outcome"]["median_ms"] is not None
    }
    second = tune()
    assert second.session_id == "cache" and first.config == second.config
    assert torch.equal(before, torch.cuda.get_rng_state())
