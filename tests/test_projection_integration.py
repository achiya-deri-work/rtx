"""Projection training contracts across tuning, activation checkpointing and replay."""

import json
from dataclasses import asdict

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from benchmarks import report_projection_static as study
from rtx.autotune.eden_projection import tune_direct_projection
from rtx.experimental_direct_projection import direct_projection


def test_screens_and_training_pairs(tmp_path):
    study.rebuild(output=tmp_path)
    for name in ("paired.csv", "screens.csv"):
        assert (tmp_path / name).read_bytes() == (study.ROOT / name).read_bytes()


def test_changed_training_sample_is_rejected(tmp_path):
    for path in study.ROOT.glob("*.json"):
        if path.name != "paired0.json":
            (tmp_path / path.name).symlink_to(path.resolve())
    path = study.ROOT / "paired0.json"
    record = json.loads(path.read_bytes())
    for row in record["results"]["1"]["mx"]["groups"][0]:
        if row[0] == "nv":
            row[1] *= 0.95
    (tmp_path / path.name).write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        study.rebuild(tmp_path, tmp_path)


def evaluate(fn, x, w, dy):
    y = fn(x, w)
    return (y, *torch.autograd.grad(y, (x, w), dy))


def same(actual, expected):
    for t, u in zip(actual, expected, strict=True):
        assert t.shape == u.shape and t.dtype == u.dtype == torch.bfloat16
        assert torch.isfinite(t).all()
        assert torch.equal(t.view(torch.uint8), u.view(torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0)
    or torch.cuda.get_device_properties(0).multi_processor_count < 128,
    reason="Single-wave SM120 schedule requires at least 128 SMs",
)
@pytest.mark.parametrize(
    "batch,width,cols", [(8, 512, 512), (8, 512, 1536), (16, 768, 768)]
)
def test_training_cache_checkpoint_graph(tmp_path, batch, width, cols):
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(304)
        x = torch.randn(
            batch, 512, width, device="cuda", dtype=torch.bfloat16
        ).requires_grad_()
        w = (
            torch.randn(cols, width, device="cuda", dtype=x.dtype)
            .mul_(0.02)
            .requires_grad_()
        )
        dy = torch.randn(batch, 512, cols, device="cuda", dtype=x.dtype).mul_(0.01)
        opts = {
            "max_trials": 16,
            "pipeline_search": width == 512,
            "output_dir": tmp_path,
        }
        state = torch.cuda.get_rng_state()
        cold = tune_direct_projection(x.detach(), w.detach(), **opts)
        hot = tune_direct_projection(x.detach().clone(), w.detach().clone(), **opts)
        assert cold.evaluated_trials > 0 and hot.evaluated_trials == 0
        assert (
            cold.config == hot.config
            and hot.tuning_evidence["qualification_trials"] == 0
        )
        assert torch.equal(state, torch.cuda.get_rng_state())
        settings = asdict(hot.config)
        print(batch * 512, width, cols, settings)

        def selected(x, w):
            return direct_projection(x, w, **settings)

        def recompute(x, w):
            return checkpoint(selected, x, w, use_reentrant=False)

        def control(x, w):
            return direct_projection(x, w)

        def compiled(fn):
            return torch.compile(
                fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )

        # Keep stochastic rounding aligned within each execution mode.
        # The forward should agree across modes as well.
        first = evaluate(control, x, w, dy)
        for ref, plain, wrapped in (
            (control, selected, recompute),
            tuple(map(compiled, (control, selected, recompute))),
        ):
            for fn in (ref, plain, wrapped):
                same(evaluate(fn, x, w, dy)[:1], first[:1])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                saved = evaluate(wrapped, x, w, dy)
            for scale in (0.0, 0.25, 1.0):
                with torch.no_grad():
                    x.normal_(std=scale)
                    w.normal_(std=0.02)
                    dy.normal_(std=0.01)
                state = torch.cuda.get_rng_state()
                expected = evaluate(ref, x, w, dy)
                after = torch.cuda.get_rng_state()
                assert not torch.equal(state, after)
                for fn in (plain, wrapped):
                    torch.cuda.set_rng_state(state)
                    same(evaluate(fn, x, w, dy), expected)
                    assert torch.equal(after, torch.cuda.get_rng_state())
                torch.cuda.set_rng_state(state)
                graph.replay()
                same(saved, expected)
                assert torch.equal(after, torch.cuda.get_rng_state())
            # Refresh the eager reference for the next mode on the new inputs.
            first = evaluate(control, x, w, dy)
