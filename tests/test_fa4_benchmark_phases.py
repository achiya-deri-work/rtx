"""CPU coverage for optional phases in the public CUDA-graph benchmark."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from benchmarks import bench_rtx_fa4 as bench
from benchmarks import bench_fa4_capacity as capacity


@pytest.mark.parametrize("phase", [None, "training", "forward"])
@pytest.mark.parametrize("mode", ["fa2", "rtx_zero_sink", "rtx_tensor_sink"])
def test_prepare_only_selected_graphs_and_oracles(monkeypatch, phase, mode):
    case = bench.Case(False, (3,), (3,), 1, 1, 4, False, 0.5)
    rng = torch.Generator().manual_seed(19)
    inputs = tuple(torch.randn(1, 3, 1, 4, generator=rng).requires_grad_() for _ in range(3))
    dout = torch.randn(inputs[0].shape, generator=rng)
    monkeypatch.setattr(bench, "input_data", lambda *_: (inputs, dout, {"scale": case.scale}))

    def api(q, k, v, scale, sink_logit=None):
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        logits = (q @ k.transpose(-2, -1)) * scale
        if sink_logit is not None:
            sink = torch.zeros_like(logits[..., :1]) + torch.as_tensor(sink_logit).reshape(1, 1, -1, 1)
            logits = torch.cat((logits, sink), -1)
        return (logits.softmax(-1)[..., :v.shape[-2]] @ v).transpose(1, 2)

    new_graph = MagicMock()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", new_graph)
    monkeypatch.setattr(torch.cuda, "graph", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(bench, "graph_kernels", lambda _: ["flash_fwd", "flash_bwd"])
    if phase == "forward":
        def unexpected_grad(*args, **kwargs):
            pytest.fail("a forward-only capture or oracle executed backward")
        monkeypatch.setattr(torch.autograd, "grad", unexpected_grad)
    kwargs = {} if phase is None else {"phases": (phase,)}
    phases = bench.PHASES if phase is None else (phase,)
    graphs, _, setup = bench.prepare(mode, api, case, 1234, **kwargs)
    assert tuple(graphs) == phases
    assert new_graph.call_count == len(phases)
    assert set(setup) & set(bench.PHASES) == set(phases)
    if "forward" in phases:
        assert set(setup["forward"]["relative_l2"]) == {"o"}
    if "training" in phases:
        expected = {"o", "dq", "dk", "dv"}
        if mode == "rtx_tensor_sink":
            expected.add("dsink")
        assert set(setup["training"]["relative_l2"]) == expected


@pytest.mark.parametrize("phase", [None, "training", "forward"])
def test_cli_times_only_declared_phases(monkeypatch, tmp_path, phase):
    output = tmp_path / "report.json"
    phases = bench.PHASES if phase is None else (phase,)
    args = ["bench_rtx_fa4", "--backends", "rtx", "--cases", "dense_mha64", "--output", str(output)]
    if phase:
        args += ["--phase", phase]
    monkeypatch.setattr(sys, "argv", args)
    context = MagicMock()
    monkeypatch.setattr(bench.multiprocessing, "get_context", lambda *_: context)
    conn = MagicMock()
    context.Pipe.return_value = (conn, MagicMock())

    def reply():
        cmd = conn.send.call_args.args[0] if conn.send.called else ("init",)
        return (1., 1.) if cmd[0] == "time" else {}

    conn.recv.side_effect = reply
    bench.main()
    worker_args = context.Process.call_args.kwargs["args"][1]
    assert worker_args.phases == phases
    timed = [args[0][1] for args, _ in conn.send.call_args_list if args[0][0] == "time"]
    assert set(timed) == set(phases)
    receipt = json.loads(output.read_text())
    assert receipt["complete"]
    assert receipt["phases"] == list(phases)
    assert tuple(receipt["cases"]["dense_mha64"]["phases"]) == phases


@pytest.mark.parametrize("phase", [None, "training", "forward"])
def test_capacity_cli_captures_and_measures_selected_phases(monkeypatch, tmp_path, phase):
    output = tmp_path / "capacity.json"
    phases = bench.PHASES if phase is None else (phase,)
    args = ["capacity", "--cases", "dense_mha64", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args + (["--phase", phase] if phase else []))
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
    props = SimpleNamespace(major=12, minor=0, uuid="gpu", name="5070", multi_processor_count=36)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: props)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(capacity.importlib.metadata, "version", lambda *_: "test")
    monkeypatch.setattr(capacity, "backend_api", lambda *_: (None, {}))
    graphs = {p: MagicMock() for p in phases}
    prepare = MagicMock(return_value=(graphs, {}, {}))
    monkeypatch.setattr(capacity, "prepare", prepare)
    clock = MagicMock(sms=36)
    clock.measure.side_effect = lambda replay, repeats: dict(elapsed_ms=10 * repeats, replays=repeats, sm_cycles=1e9)
    monkeypatch.setattr(capacity, "DeviceClock", lambda *_: clock)
    monkeypatch.setattr(capacity, "calibrate", lambda *_: {"ops_per_sm_cycle": 508})

    capacity.main()

    assert prepare.call_args.kwargs["phases"] == phases
    measured = [call.args[0] for call in clock.measure.call_args_list]
    assert len(measured) == 7 * len(phases)
    assert all(measured.count(graphs[p].replay) == 7 for p in phases)
    receipt = json.loads(output.read_text())
    assert receipt["complete"]
    assert receipt["phases"] == list(phases)
    assert tuple(receipt["cases"]["dense_mha64"]["phases"]) == phases
