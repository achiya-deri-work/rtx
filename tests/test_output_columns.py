"""Verify the D512 single-orientation pack, graph replay and study provenance."""

import csv
import json

import pytest
import torch

from benchmarks import report_output_columns as report

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)


@gpu
@pytest.mark.parametrize("m,n,d", [(128, 256, 384), (8192, 512, 512)])
def test_pack(m, n, d):
    from benchmarks import output_dw_pack as op

    def tensor(width):
        return torch.randn(m * width + 1, device="cuda", dtype=torch.bfloat16)[1:].view(
            m, width
        )

    x, y, w = (
        tensor(d),
        tensor(n),
        torch.randn(n, d, device="cuda", dtype=torch.bfloat16),
    )
    seeds = torch.tensor([43, 435897275971, 228887], device="cuda")
    for i in range(3):
        if i == 1:
            y[::3] = 0
            y[1::3] = -0.0
            y[2::3, 0] *= 2**-85
            x[:, ::13] = 0
        if i == 2:
            y.zero_()
        _, _, q, a, _, f, t, h, _, _ = op.ind._axes(y, seeds, i, [x, w], True)
        got = op.pack(y, x, seeds[i : i + 1].view(torch.int32))
        for u, v in zip(got, (q, t, a, h, f), strict=True):
            assert u.shape == v.shape and u.dtype == v.dtype
            assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))


@gpu
def test_changed_inputs_and_graph_lifetime():
    from benchmarks import bench_output_dw_pack as b

    with torch.cuda.stream(torch.cuda.Stream()):
        key = b.config()
        y, x, w, s = b.inputs()

        def execute(mode):
            return b.op.columns(y, x, w, s, 1, key, mode)

        graphs = [b.capture(lambda k=k: execute(k)) for k in b.op.MODES]
        for _ in range(2):
            for dst, src in zip((y, x, w, s), b.inputs(), strict=True):
                dst.copy_(src)
            for graph, _ in graphs:
                graph.replay()
            reference = b.reference(y, x, w, s, key)
            for _, out in graphs:
                for u, v in zip(out, reference, strict=True):
                    assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))
        with pytest.raises(ValueError):
            execute("invalid")


def test_report(tmp_path):
    report.report(out=tmp_path)
    files = list(tmp_path.glob("*.csv"))
    assert len(files) == 6
    for f in files:
        assert f.read_bytes() == (report.ROOT / f.name).read_bytes()


@pytest.mark.parametrize(
    "field", ["history", "checks", "final", "control", "mode", "rows"]
)
def test_invalid_replay(field):
    base, screen, study = report.parent.load_screen(report.parent.ROOT, "muon", 751)
    data = json.loads((report.ROOT / "muon751.json").read_bytes())
    raw = (report.parent.ROOT / "follow/muon751.json").read_bytes()
    if field == "rows":
        data[field][0]["count"] += 1
    else:
        data[field] = None
    with pytest.raises(AssertionError):
        report.validate(data, raw, base, screen, study)


@gpu
def test_shared_bits():
    from benchmarks import bench_output_dw_pack as b
    from benchmarks import output_shared_read as shared

    with torch.cuda.stream(torch.cuda.Stream()):
        key = b.config()
        y, x, w, s = b.inputs()
        seed = s[1:2].view(torch.int32)
        runner, *_ = shared._resolve_partial_bwd_runner(y, x, w, key, "dx")
        operands = (
            runner.quantized_a,
            runner.quantized_b,
            runner.scales_a,
            runner.scales_b,
        )

        def execute(mode):
            return shared.run(y, x, w, seed, key, mode)

        graphs = [b.capture(lambda k=k: execute(k)) for k in shared.MODES]
        for i in range(2):
            for dst, src in zip((y, x, w, s), b.inputs(), strict=True):
                dst.copy_(src)
            if i:
                y[:256].zero_()
                y[256:1024] *= 2**-87
                y[1024:2048] = torch.arange(512, device=y.device, dtype=y.dtype)
                y[2048:4096, ::32] = -0.0
                w[:, ::32] = 0
            reference = b.reference(y, x, w, s, key)
            want = [p.view(torch.uint8).clone() for p in operands]
            for graph, out in graphs:
                for p in operands:
                    p.view(torch.uint8).fill_(255)
                graph.replay()
                for u, v in zip(operands, want, strict=True):
                    assert torch.equal(u.view(torch.uint8), v)
                for u, v in zip(out, reference, strict=True):
                    assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))


def test_followup(tmp_path):
    from benchmarks import report_output_followup as follow

    follow.report(out=tmp_path)
    with (tmp_path / "search.csv").open() as f:
        ranks = list(csv.DictReader(f))
    assert [r["config"] for r in ranks[:3]] == [
        k + "_dx_first" for k in follow.SHORT[3:]
    ]
    files = list(tmp_path.glob("*.csv"))
    assert len(files) == 6
    for f in files:
        assert f.read_bytes() == (report.ROOT / f.name).read_bytes()


@pytest.mark.parametrize("field", ["history", "plans", "rows"])
def test_invalid_search_replay(field):
    from benchmarks import report_output_followup as follow

    root = follow.ROOT
    data = json.loads((root / "recheck/muon751.json").read_bytes())
    if field == "rows":
        data[field][0]["gpu_ms"] = float("nan")
    else:
        data[field]["q1g0"] = (
            data[field]["mx"] if field == "history" else data[field]["q0g0"]
        )
    with pytest.raises(AssertionError):
        follow.audit_replay(data, 751, json.loads((root / "search.json").read_bytes()))


@pytest.mark.parametrize("field", ["extra", "history", "task", "final", "rows"])
def test_invalid_fresh_seed(field):
    from benchmarks import report_output_followup as follow

    data = json.loads((report.ROOT / "confirm/adamw881.json").read_bytes())
    base, *_ = report.parent.load_screen(report.parent.ROOT, "adamw", 751)
    if field == "extra":
        data[field]["start"] = 0
    elif field == "history":
        data[field]["early"][11][2] = 0
    elif field == "task":
        data[field]["mask_seed"] += 1
    elif field == "rows":
        data[field][4]["count"] -= 1
    else:
        data[field]["early"]["rng"] = "wrong"
    with pytest.raises(AssertionError):
        follow.audit_confirmation(data, 881, base)
