"""State-specific search, fullgraph reuse and forward-owned gradient schedules."""
from dataclasses import asdict, replace
import json
import os
import subprocess
import sys

import pytest
import torch

import rtx
from rtx.configs.glu import GLUTrainingConfig, MXFP8GLUPrequantConfig
from rtx.kernels.mxfp8 import MXFP8Problem


gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                         reason="SM12x required")


@gpu
def test_saved_situ_backward_in_fresh_process(tmp_path):
    # Import only the public SiTU entry point. A suite-wide import of rtx.mlp
    # would register dequantization even when the warm AOT graph skipped _grad.
    script = """
import sys
import torch
from torch._dynamo.utils import counters
from rtx import nvfp4_mlp

def forward(x, gu, down):
    return nvfp4_mlp(x, gu, down, backward_state="mxfp8")

torch.manual_seed(923)
args = tuple(torch.randn(n, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
             for n in (128, 256, 128))
y = torch.compile(forward, fullgraph=True, dynamic=False)(*args)
dy = torch.randn_like(y)
actual = (y, *torch.autograd.grad(y, args, dy))
if sys.argv[1] == "warm":
    assert counters["aot_autograd"]["autograd_cache_hit"], counters["aot_autograd"]
ref = forward(*args)
for a, b in zip(actual, (ref, *torch.autograd.grad(ref, args, dy)), strict=True):
    torch.testing.assert_close(a, b, rtol=0, atol=0)
"""
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
               TORCHINDUCTOR_FX_GRAPH_CACHE="1", TORCHINDUCTOR_AUTOGRAD_CACHE="1")
    for phase in ("cold", "warm"):
        subprocess.run([sys.executable, "-c", script, phase], env=env, check=True, timeout=240)


def test_glu_training_choices_roundtrip():
    from rtx.autotune.glu_training import _choices
    for shape in ((128, 256, 128), (129, 194, 97), (16384, 2048, 512)):
        problem = MXFP8Problem(*shape)
        choices = _choices(problem)
        assert choices and len(choices) == len(set(choices))
        for c in choices:
            assert c.implementation_rejection(problem) is None
            config = GLUTrainingConfig(MXFP8GLUPrequantConfig(), c, shape)
            assert GLUTrainingConfig.from_dict(json.loads(json.dumps(asdict(config)))) == config


@gpu
@pytest.mark.parametrize("gate", [True, False])
def test_noisy_saved_training_uses_checked_seed_only(gate, tmp_path, monkeypatch):
    from rtx import _glu_autotune, _nvfp4_mlp_autotune
    from rtx.autotune.measurement import runtime_timing_metadata
    from rtx.autotune.orchestrator import NoEligibleTimingError
    from rtx.autotune.glu import tune_mxfp8_glu
    from rtx.autotune.nvfp4_mlp import tune_nvfp4_mlp

    measurements = []
    def noisy(graph, **kwargs):
        measurements.append(1)
        values = [1., 1., 2.]
        return values, runtime_timing_metadata(values)

    monkeypatch.setattr("rtx.autotune._compiled_training.measure_graph_batches", noisy)
    cls = rtx.MXFP8GLU if gate else rtx.NVFP4MLP
    policy = rtx.AutotunePolicy(max_trials=1, samples=3, confirmation_repeats=0, exploration_trials=0)
    layer = cls(128,128,device="cuda",autotune="balanced",tuning_policy=policy,
                autotune_cache_dir=tmp_path,backward_state="mxfp8")
    x = torch.randn(128,128,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    cache = _glu_autotune if gate else _nvfp4_mlp_autotune
    dy = torch.randn_like(x)
    def run():
        with pytest.warns(RuntimeWarning, match="without installing a winner"):
            y = layer(x)
        return (y, *torch.autograd.grad(y, (x,*layer.parameters()), dy))
    first = run()
    cache.SELECTIONS.clear()
    second = run()
    for a,b in zip(first,second,strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert len(measurements) == 1
    assert not list(tmp_path.rglob("runtime_winners/**/*.json"))
    opts = dict(tuning_policy=policy, output_dir=tmp_path/"offline", backward_state="mxfp8")
    with pytest.raises(NoEligibleTimingError):
        if gate:
            tune_mxfp8_glu(x,layer.weight,backend="prequant",**opts)
        else:
            tune_nvfp4_mlp(x,layer.gate_up_weight,layer.down_weight,**opts)


@gpu
@pytest.mark.parametrize("kind,fmt", [("gate","bf16"), ("gate","mxfp8"), ("situ","bf16")])
def test_saved_training_first_hit(kind, fmt, tmp_path, monkeypatch):
    from rtx import _glu_autotune, _nvfp4_mlp_autotune
    torch.manual_seed(2743)
    gate = kind == "gate"
    cache = _glu_autotune if gate else _nvfp4_mlp_autotune
    family = "mxfp8_glu_prequant_train" if gate else "nvfp4_saved_mlp"
    cls = rtx.MXFP8GLU if gate else rtx.NVFP4MLP
    extra = dict(output_format=fmt) if gate else dict(config=replace(rtx.NVFP4MLPConfig(), hidden_dtype="bf16"))
    policy = rtx.AutotunePolicy(max_trials=4, backward_trials=2, warmup=1, samples=5, calls_per_sample=3,
                                max_seconds=90, confirmation_repeats=0, exploration_trials=0)
    layer = cls(128,128,device="cuda",autotune="balanced",tuning_policy=policy,autotune_cache_dir=tmp_path,
                backward_state="bf16", **extra)
    x = torch.randn(128,128,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    dy = torch.randn_like(x)
    leaves = (x, *layer.parameters())
    def result(y):
        if fmt == "mxfp8" and hasattr(y, "payload"):
            y = y.dequantize()
        return (y, *torch.autograd.grad(y,leaves,dy))
    def winners():
        return set(tmp_path.rglob(f"runtime_winners/{family}/**/*.json"))
    def call(value):
        y = layer(value)
        return y.dequantize() if fmt == "mxfp8" else y
    compiled = torch.compile(call,fullgraph=True,dynamic=False)
    results = []
    for state in ("bf16","mxfp8"):
        before = winners()
        layer.backward_state = state
        y = compiled(x)
        winner, = winners()-before
        data = json.loads(winner.read_text())["config"]
        if gate:
            config = GLUTrainingConfig.from_dict(data)
            ref = rtx.mxfp8_glu(x,layer.weight,config=config,backward_state=state,output_format=fmt)
        else:
            config = rtx.NVFP4MLPConfig.from_dict(data)
            ref = rtx.nvfp4_mlp(x,*leaves[1:],config=config,backward_state=state)
        results.append((y,result(ref)))
        assert all(t.grad is None for t in leaves)
    assert len(winners()) == 2
    journals = list(tmp_path.rglob("observations.jsonl"))
    assert len(journals) == 2
    for path in journals:
        trials = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(trials) == 2
        for trial in trials:
            if trial["outcome"]["status"] == "ok":
                metadata = trial["outcome"]["metadata"]
                assert metadata["actual_calls_per_sample"] >= metadata["requested_calls_per_sample"] == 3
                assert metadata["min_batch_ms"] == 2 * 4**len(metadata["rejected_batches"])
                assert metadata["queued"] and len(metadata["rejected_batches"]) <= 2
        assert any(t["outcome"]["status"]=="ok" and len(t["outcome"]["metadata"]["numerics"])==len(leaves)+1
                   for t in trials)
    cache.SELECTIONS.clear()
    for y, expected in reversed(results):
        torch.testing.assert_close(result(y),expected,atol=0,rtol=0)
    def fail(*args,**kwargs):
        pytest.fail("durable winner retuned")
    monkeypatch.setattr("rtx.autotune.glu.tune_mxfp8_glu" if gate else "rtx.autotune.nvfp4_mlp.tune_nvfp4_mlp",fail)
    torch.testing.assert_close(result(compiled(x)),results[-1][1],atol=0,rtol=0)
