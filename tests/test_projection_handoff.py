"""Scope, every BF16 peak, eager, replay and selection for K512 projections."""

import json
from dataclasses import asdict
from functools import partial

import pytest
import torch

from benchmarks.compare_eden_pack import validate
from benchmarks.compare_situ_mx import capture
from rtx.autotune.eden_projection import _direct_plans, tune_direct_projection
from rtx.experimental_direct_projection import (
    _handoff_projection,
    direct_projection,
)

gpu = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0)
    or torch.cuda.get_device_properties(0).multi_processor_count < 128,
    reason="SM120 with at least 128 SMs required",
)


@pytest.fixture
def fresh_compile_cache():
    # These four shapes capture both the reference and the new plan under
    # the same Python code object. Keep their guards local to each test.
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def test_search_limits():
    for m, d, n, sms, enabled in (
        (4096, 512, 512, 128, True),
        (4096, 512, 512, 127, False),
        (2048, 512, 768, 170, True),
        (1024, 512, 1536, 170, True),
        (4096, 512, 1536, 170, False),
        (4096, 768, 512, 170, False),
        (8192, 512, 512, 170, False),
    ):
        for save in (False, True, None):
            axes, plans = _direct_plans(m, d, n, sms, save)
            candidates = {p for p in plans if p.fwd.startswith("handoff")}
            expected = (
                {"handoff_3", "handoff_4"} if enabled and save is not True else set()
            )
            assert {k for k in axes["fwd"] if k.startswith("handoff")} == expected
            assert {p.fwd for p in candidates.intersection(plans[:4])} == expected
            assert all(not p.prepack for p in candidates)
            assert not any(k.startswith("handoff") for k in axes["dx"])
    axes, _ = _direct_plans(4096, 512, 512, 170, None, sm120=False)
    assert not any(f.startswith("handoff") for f in axes["fwd"])
    x = torch.empty(512, 512, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="handoff"):
        direct_projection(x, x, prepack=True, fwd="handoff_4")
    with pytest.raises(ValueError, match="handoff"):
        direct_projection(
            x.T.contiguous().reshape(1024, 256), x.reshape(1024, 256), fwd="handoff_3"
        )


@gpu
def test_peak_sweep():
    from rtx.experimental_eden_projection import _pack_pair
    from rtx.kernels.eden_projection import HandoffPack
    from rtx.kernels.mxfp8_saved import launch

    peaks = (
        torch.arange(32768, device="cuda", dtype=torch.int32)
        .clamp_max(0x7F7F)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    x = peaks[:, None].expand(-1, 16).clone().view(1024, 512)
    w = -x
    for random in [False, True]:
        if random:
            for t in (x, w):
                t.normal_()
                t[::3, ::7] = 0
        expected = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        qx, sx, qw, sw, f = actual = [torch.empty_like(t) for t in expected]
        launch(HandoffPack(512, True), 1024, 1024, x, w, f, qx, sx, qw, sw)
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@gpu
@pytest.mark.parametrize(
    "m,n,stages", [(4096, 512, 3), (4096, 512, 4), (1024, 1536, 4), (128, 128, 3)]
)
def test_handoff_replay(m, n, stages, fresh_compile_cache):
    with torch.cuda.stream(torch.cuda.Stream()):

        def draw(r):
            return (
                torch.empty(r * 512 + 1, dtype=torch.bfloat16, device="cuda")[1:]
                .view(r, 512)
                .normal_()
            )

        x, w = draw(m), draw(n).mul_(0.02)
        if n == 128:
            torch.library.opcheck(_handoff_projection, (x, w, stages))
            with pytest.raises(ValueError, match="one SM120 wave"):
                _handoff_projection(x, w, 2)
        assert torch.equal(_handoff_projection(x, w, stages), direct_projection(x, w))
        x.requires_grad_()
        w.requires_grad_()
        y = torch.randn(m, n, device="cuda", dtype=x.dtype)
        op = partial(direct_projection, parallel="dw_first", dw="64x64")
        ref = capture(op, (x, w), y)
        new = capture(partial(op, fwd=f"handoff_{stages}"), (x, w), y)
        validate(ref, new, x, w, y)
        torch.cuda.current_stream().synchronize()


@gpu
def test_tuner(tmp_path):
    x = torch.randn(4096, 512, dtype=torch.bfloat16, device="cuda")
    w = torch.randn_like(x[:512]).mul_(0.02)
    state = torch.cuda.get_rng_state()
    tune = partial(
        tune_direct_projection, x, w, output_dir=tmp_path, max_trials=8, prepack=False
    )
    result = tune()
    assert result.evaluated_trials == 8
    observations = [
        json.loads(line)
        for line in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    candidates = [r for r in observations if r["config"]["fwd"].startswith("handoff")]
    assert {r["config"]["fwd"] for r in candidates} == {"handoff_3", "handoff_4"}
    backward = [
        r for r in observations if "context.workload.phase=backward" in r["features"]
    ]
    assert {r["config"]["dx"] for r in backward} >= {"coop_3", "coop_4"}
    assert {r["config"]["fwd"] for r in backward} == {result.config.fwd}
    assert all(r["outcome"]["status"] == "ok" for r in candidates)
    cached = tune()
    assert cached.evaluated_trials == 0 and cached.config == result.config
    assert torch.equal(
        direct_projection(x, w, **asdict(result.config)), direct_projection(x, w)
    )
    assert torch.equal(state, torch.cuda.get_rng_state())


@gpu
def test_cooperative_prepack_tuner(tmp_path):
    x = torch.randn(4096, 512, dtype=torch.bfloat16, device="cuda")
    w = torch.randn_like(x[:512]).mul_(0.02)
    kw = {"output_dir": tmp_path, "max_trials": 10, "prepack": True}
    result = tune_direct_projection(x, w, **kw)
    trials = [
        json.loads(line)
        for line in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    for key in ("fwd", "dx"):
        assert {r["config"][key] for r in trials} >= {"coop_3", "coop_4"}
    assert all(r["outcome"]["status"] == "ok" for r in trials)
    cached = tune_direct_projection(x, w, **kw)
    assert cached.evaluated_trials == 0 and cached.config == result.config


def test_score_requires_registered_runs_and_all_draws():
    from pathlib import Path

    from benchmarks.score_nvfp4_goal import coverage, handoff_record, score

    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal"
    phases = []
    for gpu in range(2):
        study = f"projection_direct/handoff/confirm{gpu}"
        data = json.loads((root / (study + ".json")).read_text())
        rows = list(score(study, handoff_record(data)))
        phases.extend(rows)
        with pytest.raises(ValueError, match="registered"):
            handoff_record(data | {"runtime": False})
        data["checked_seeds"]["wave2"].pop()
        with pytest.raises(ValueError, match="registered"):
            handoff_record(data)
    (entry,) = coverage(phases)
    assert entry["shape"] == "4096x512x512" and entry["repeat"] is not None
    with pytest.raises(ValueError, match="second GPU"):
        list(coverage(phases[:3]))


def test_cooperative_axes_and_prepack_constraints():
    expected = {"coop_3", "coop_4"}
    for m, d, n, fw, dx in (
        (4096, 512, 512, True, True),
        (4096, 256, 512, False, True),
        (4096, 512, 256, True, False),
        (4096, 768, 512, False, False),
        (8192, 512, 512, False, False),
    ):
        for save in (False, True, None):
            axes, plans = _direct_plans(m, d, n, 170, save)
            assert expected.intersection(axes["fwd"]) == (
                expected if fw and save is not False else set()
            )
            assert expected.intersection(axes["dx"]) == (expected if dx else set())
            assert all(p.prepack for p in plans if p.fwd in expected)
            if dx:
                assert expected.issubset({p.dx for p in plans[:8]})
    axes, _ = _direct_plans(4096, 512, 512, 170, None, sm120=False)
    assert not expected.intersection(axes["fwd"] + axes["dx"])
    x = torch.empty(512, 512, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="prepacking"):
        direct_projection(x, x, fwd="coop_3")
    with pytest.raises(ValueError, match="dX"):
        direct_projection(x, x[:256], dx="coop_4")


@gpu
@pytest.mark.parametrize(
    "stage,prepack,parallel",
    [(3, False, "serial"), (4, True, "dx_first"), (3, True, "dw_first")],
)
def test_cooperative_packed_products(stage, prepack, parallel, fresh_compile_cache):
    from rtx.experimental_direct_projection import _cooperative_product, _direct_pack

    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(
            4096, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        w = torch.randn_like(x[:512]).mul_(0.02).requires_grad_()
        dy = torch.randn_like(x)
        key = f"coop_{stage}"
        if prepack:
            qx, sx, qw, sw, *_, f = _direct_pack(x.detach(), w.detach())
            # Torch 2.15 schema_check_mode multiplies FP8 buffers, which
            # raises on CUDA. Check input preservation byte by byte.
            inputs = (qx, qw, sx, sw, f)
            copies = [v.clone() for v in inputs]
            torch.library.opcheck(
                _cooperative_product,
                (*inputs, key),
                test_utils=(
                    "test_autograd_registration",
                    "test_faketensor",
                    "test_aot_dispatch_dynamic",
                ),
            )
            for x0, x1 in zip(inputs, copies, strict=True):
                assert torch.equal(x0.view(torch.uint8), x1.view(torch.uint8))
        op = partial(direct_projection, dw="64x64", parallel=parallel, prepack=prepack)
        cfg = partial(op, fwd=key if prepack else "handoff_4", dx=key)
        ref = capture(op, (x, w), dy)
        new = capture(cfg, (x, w), dy)
        validate(ref, new, x, w, dy)

        # Autograd uses the serial single-product branch when dW is absent.
        def dx(fn):
            return torch.autograd.grad(fn(x, w.detach()), x, dy)[0]

        rng = torch.cuda.get_rng_state()
        expect = dx(op)
        torch.cuda.set_rng_state(rng)
        assert torch.equal(dx(cfg), expect)
        torch.cuda.current_stream().synchronize()


@gpu
def test_neighbor_scale_error():
    from benchmarks.eden_qkv_source import decode
    from benchmarks.projection_neighbor import pack
    from rtx.experimental_eden_projection import _pack_pair

    for n in (512, 1536):
        x = torch.randn(512, 512, device="cuda").bfloat16()
        w = torch.randn(n, 512, device="cuda").mul_(0.02).bfloat16()
        x[::2] = 0
        x[1::7].mul_(8.0)
        ref = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        prev = None
        for radius in (0, 1, 2):
            qx, sx, qw, sw, f = out = pack(x, w, radius)
            if radius == 0:
                for actual, expected in zip(out, ref, strict=True):
                    assert torch.equal(
                        actual.view(torch.uint8), expected.view(torch.uint8)
                    )
            loss = torch.cat(
                [
                    (t.float() - decode(q, s, f[i]).float())
                    .view(-1, 16)
                    .square()
                    .sum(1)
                    for i, (t, q, s) in enumerate([(x, qx, sx), (w, qw, sw)])
                ]
            )
            if prev is not None:
                assert (loss <= prev + 1e-7).all()
            prev = loss
