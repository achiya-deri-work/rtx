"""D1024 held-out rounding replication and its fused gradient implementation."""

import json
from copy import deepcopy

import pytest
import torch

from benchmarks import report_rounding_width as audit


def test_tables(tmp_path):
    for opt in audit.OPTS:
        for seed in audit.SEEDS:
            path = audit.DEFAULT / f"{opt}{seed}.json"
            (tmp_path / path.name).symlink_to(path.resolve())
    audit.report(tmp_path)
    for name in ("seeds.csv", "groups.csv", "summary.csv", "curves.csv"):
        assert (tmp_path / name).read_bytes() == (audit.DEFAULT / name).read_bytes()


def test_reject_unmatched_controls():
    base = json.loads((audit.DEFAULT / "adamw741.json").read_bytes())
    for key in ("control", "rng", "order", "rounding", "window"):
        data = deepcopy(base)
        if key == "control":
            data["history"]["nn"][1043][2] *= 1.01
        if key == "rng":
            data["rng"]["nearest"] = "0" * 64
        if key == "order":
            data["rows"][0], data["rows"][1] = data["rows"][1], data["rows"][0]
        if key == "rounding":
            data["setup"]["nearest"]["changed"] -= 1
        if key == "window":
            data["extra"]["inputs"] = "0" * 64
        with pytest.raises(AssertionError):
            audit.validate(data, "adamw", 741)


@pytest.mark.skipif(
    torch.__version__.split(".")[:2] != ["2", "15"]
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0),
    reason="Torch 2.15 and SM120 required",
)
def test_inline_nearest():
    """Compare explicit FP32 grids with a constant inside each CuTe pack."""
    from benchmarks import masked_rounding_width as run
    from benchmarks.trace_rounding_width import explicit_plan

    study = run.streams.study
    eden = study.eden
    plan = json.loads((audit.ROOT / "d1024/plans.json").read_bytes())["situ"]["nv"]
    base = eden.SiTUSchedule(**plan)
    fast = eden.SiTUSchedule(**{**plan, "adjoint_path": "paired_evict"})
    schedule = explicit_plan(base)

    def model(x, g, w):
        return eden.situ_eden(x, g, w, schedule=fast, rotation_size=16)

    def materialized(x, g, w):
        unused = x.new_empty((4, 128), dtype=torch.float32)
        return study._Choice.apply(x, g, w, schedule, "nearest", unused)

    with torch.cuda.stream(torch.cuda.Stream()):
        args = [
            torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
            for shape in ((8192, 1024), (5120, 1024), (1024, 2560))
        ]
        dy = torch.randn_like(args[0])
        graphs = []
        for fn in (materialized, model):
            torch.compiler.reset()
            rewrite = run.Rewrite(True) if fn is model else None
            compiled = torch.compile(
                fn,
                fullgraph=True,
                dynamic=False,
                options={
                    "post_grad_custom_pre_pass": rewrite,
                    "fx_graph_cache": False,
                    "triton.cudagraphs": False,
                },
            )
            for _ in range(2):
                torch.autograd.grad(compiled(*args), args, dy)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                value = compiled(*args)
                grads = torch.autograd.grad(value, args, dy)
            if rewrite:
                assert rewrite.changed == 2 and rewrite.round.counts["situ"] == 1
            graphs.append((graph, (value, *grads)))
        for seed in (741, 742, 743):
            torch.manual_seed(seed)
            with torch.no_grad():
                for arg in args:
                    arg.normal_(std=1.0 if arg is args[0] else 0.02)
                dy.normal_(std=0.01)
                if seed == 742:
                    args[0][::5].zero_()
                    dy[::7].zero_()
            state = torch.cuda.get_rng_state()
            graphs[0][0].replay()
            after = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(state)
            graphs[1][0].replay()
            assert torch.equal(after, torch.cuda.get_rng_state()) and not torch.equal(
                state, after
            )
            for a, b in zip(graphs[0][1], graphs[1][1], strict=True):
                assert torch.isfinite(a).all() and torch.equal(
                    a.view(torch.uint8), b.view(torch.uint8)
                )


def test_direction_and_shares():
    import numpy as np

    from benchmarks import report_width_trace as tr

    # Scalar rescaling in one head and a quarter turn in another.
    sample = np.array([[1, 4, 1], [1, 1, 2], [1, 1, 4], [0, 1, 1]], dtype=np.float64)
    np.testing.assert_equal(tr.direction(sample), [0, 2, 4, 0])
    values = np.zeros((2, 4, 3, 1, 8, 52, 6))
    values[..., 0:3] = [1, 1, 2]
    values[..., 0, :3] = [1, 4, 1]
    values[:, :, 1, ..., 2] *= 0.75
    values[:, :, 1, :, :, 0, 2] = 1
    result = tr.rows(np.array([1, 384, 512, 640]), ["raw"], values, "muon")
    group = {
        r["role"]: r for r in result if r["window"] == "late" and r["variant"] == "nn"
    }
    assert group["all"]["direction_fraction"] == pytest.approx(102 / 103)
    assert group["q"]["direction_fraction"] == pytest.approx(30 / 31)
    assert group["q"]["share"] == pytest.approx(31 / 103)
    assert group["v"]["share"] == pytest.approx(32 / 103)
    assert group["gate"]["share"] == pytest.approx(2 / 103)
    assert group["block_2"]["share"] == pytest.approx(1 / 8)


def test_trace_tables(tmp_path):
    from benchmarks import report_width_trace as tr

    for ext in ("npz", "json"):
        for path in audit.DEFAULT.glob("*." + ext):
            (tmp_path / path.name).symlink_to(path.resolve())
    tr.report(tmp_path)
    for name in ("trace.csv", "widths.csv", "heads.csv", "spikes.csv"):
        assert (tmp_path / name).read_bytes() == (audit.DEFAULT / name).read_bytes()
