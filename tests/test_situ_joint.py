"""Rounding by rotation interaction, archive pairing and fullgraph replay."""

import json
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pytest
import torch

from benchmarks import report_situ_joint as audit


def test_contrast():
    effects = audit.contrast({"s16": 0.48, "s1": 0.47, "n16": 0.475, "n1": 0.469}, "1")
    assert effects["both"] == pytest.approx(-0.011)
    assert effects["nearest_given_short"] == pytest.approx(-0.001)
    assert effects["interaction"] == pytest.approx(0.004)
    assert effects["rotation_given_nearest"] == pytest.approx(-0.006)


def test_gradient_windows():
    norm = np.ones(1500)
    norm[[63, 64, 382, 383, 1499]] = [2, 3, 4, 5, 6]
    stats = list(audit.stability(norm))
    assert [x["max"] for x in stats] == [2, 4, 6]
    assert [x["clipped"] for x in stats] == [1, 2, 2]
    norm[100] = 0
    with pytest.raises(AssertionError):
        list(audit.stability(norm))


@pytest.mark.parametrize("width", [512, 1024])
@pytest.mark.parametrize("opt", ["muon", "adamw"])
def test_projection_share_matches_independent_trace(width, opt):
    cells = list(audit.blocks(width, opt))
    reference = [r for r in audit.stages() if (r["width"], r["opt"]) == (width, opt)]
    for stage, key in [("raw", "raw_share"), ("update", "share")]:
        rows = [r for r in cells if r["window"] == "late" and r["stage"] == stage]
        assert len(rows) == audit.SHAPES[width][1]
        for r in reference:
            cols = {
                "qk": ["q", "k"],
                "situ": ["gate", "up", "down"],
                "all": ["share"],
            }.get(r["role"], [r["role"]])
            assert sum(row[k] for k in cols for row in rows) == pytest.approx(
                r[key], abs=1e-12
            )


def test_archive(tmp_path):
    for f in audit.DEFAULT.glob("*.json"):
        (tmp_path / f.name).symlink_to(f.resolve())
    audit.report(tmp_path)
    assert (tmp_path / "index.html").read_bytes() == (
        audit.DEFAULT / "index.html"
    ).read_bytes()
    for k in audit.TABLES:
        assert (tmp_path / (k + ".csv")).read_bytes() == (
            audit.DEFAULT / (k + ".csv")
        ).read_bytes()


@pytest.mark.parametrize("failure", ["rng", "history", "counts", "order", "nan"])
def test_reject_invalid_comparison(tmp_path, failure):
    filename = "d512_muon741.json"
    r = json.loads((audit.DEFAULT / filename).read_text())
    if failure == "rng":
        r["rng"] = "0" * 64
    elif failure == "history":
        r["history"]["n16"][10][2] += 0.01
    elif failure == "counts":
        r["counts"]["n1"]["gate"] = 0
    elif failure == "order":
        r["rows"].reverse()
    else:
        r["late"]["n4"][-1][1][0] = float("nan")
    (tmp_path / filename).write_text(json.dumps(r))
    with pytest.raises(AssertionError):
        list(audit.measured(audit.verify(tmp_path, 512, "muon", 741)))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)
@pytest.mark.parametrize("width,overlap", [(512, False), (1024, False), (512, True)])
def test_nearest_both_partners(width, overlap):
    from benchmarks import masked_situ_joint as joint
    from benchmarks.trace_rounding_width import explicit_plan

    study = joint.streams.study
    eden = study.eden
    plan = json.loads((audit.wide.ROOT / f"d{width}/plans.json").read_bytes())["situ"][
        "nv"
    ]
    schedule = explicit_plan(eden.SiTUSchedule(**plan))
    fast = eden.SiTUSchedule(**{**plan, "adjoint_path": "paired_evict"})

    select = joint.select
    if overlap:
        from benchmarks import masked_situ_transfer as transfer

        # Reference keeps explicit 0.5 draws and the original serial kernel.
        select = transfer.tuned_span
        fast = eden.SiTUSchedule(
            **json.loads(transfer.packed.plan_bytes(512, "adamw", overlap=True))[
                "situ"
            ]["nv"]
        )

    def materialized(x, g, w):
        bank = x.new_empty((4, 128), dtype=torch.float32)
        return study._Choice.apply(x, g, w, schedule, "nearest", bank)

    def fused(x, g, w):
        return eden.situ_eden(x, g, w, schedule=fast, rotation_size=16)

    def capture(fn, context, rules):
        torch.compiler.reset()
        compiled = torch.compile(
            fn,
            fullgraph=True,
            dynamic=False,
            options={
                "post_grad_custom_pre_pass": rules,
                "fx_graph_cache": False,
                "triton.cudagraphs": False,
            },
        )
        with context:
            for _ in range(2):
                torch.autograd.grad(compiled(*args), args, dy)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                value = compiled(*args)
                grads = torch.autograd.grad(value, args, dy)
            if rules:
                assert rules.changed == 2 and rules.round.counts["situ"] == 1
        return graph, (value, *grads)

    h = audit.SHAPES[width][0]
    with torch.cuda.stream(torch.cuda.Stream()):
        args = [
            torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
            for shape in ((8192, width), (2 * h, width), (width, h))
        ]
        dy = torch.randn_like(args[0])
        variants = {}
        for span in (16, 1, 2, 4) if width == 512 else (16, 1, 4):
            # The D512 training pass requires six layers. Use the same replacement
            # without its whole-model count check for this single-layer graph.
            rule = joint.wide.Rewrite(True)
            ctx = joint.rot.use(span) if span != 16 else nullcontext()
            pair = joint.streams.nearest if width == 512 else joint.wide.nearest
            with patch.object(joint.wide, "nearest", pair):
                variants[span] = (
                    capture(materialized, ctx, None),
                    capture(fused, select(span), rule),
                )
        for seed in (741, 742):
            torch.manual_seed(seed)
            with torch.no_grad():
                for p in args:
                    p.normal_(std=1 if p is args[0] else 0.02)
                dy.normal_(std=0.01)
                if seed == 742:
                    args[0][::5].zero_()
                    dy[::7].zero_()
            initial = torch.cuda.get_rng_state()
            after = None
            for span, (explicit, inline) in variants.items():
                for graph, _ in (explicit, inline):
                    torch.cuda.set_rng_state(initial)
                    graph.replay()
                    if after is None:
                        after = torch.cuda.get_rng_state()
                        assert not torch.equal(initial, after)
                    assert torch.equal(after, torch.cuda.get_rng_state())
                for i, (a, b) in enumerate(zip(explicit[1], inline[1], strict=True)):
                    assert torch.isfinite(a).all()
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    assert torch.equal(b, variants[16][1][1][i]) == (
                        i < 2 or span == 16
                    )
