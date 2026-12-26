"""Check independent CUDA stream choices and conditional variance attribution."""

import json
from itertools import permutations

import numpy as np
import pytest
import torch

from benchmarks import report_situ_streams as audit


def test_report(tmp_path):
    for ext in ("npz", "json"):
        for f in audit.DEFAULT.glob("*." + ext):
            (tmp_path / f.name).symlink_to(f.resolve())
    audit.report(tmp_path)
    for f in ("samples", "shares", "scores", "norms", "timing"):
        assert (tmp_path / f"{f}.csv").read_bytes() == (
            audit.DEFAULT / f"{f}.csv"
        ).read_bytes()


def test_variation():
    from benchmarks import trace_situ_streams as run

    data = torch.randn(
        16, 5, 13, dtype=torch.float64, generator=torch.Generator().manual_seed(428)
    )
    h = run.contrasts(data)
    sq = h.square().sum(-1).T.numpy()
    changes, credit = audit.allocate(sq)
    direct = np.stack(
        [
            0.5 * (data - data[torch.arange(16) ^ k]).square().sum(-1).mean(0).numpy()
            for k in range(16)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(changes, direct, rtol=1e-11, atol=1e-12)
    expected = np.zeros_like(credit)
    for order in permutations(range(4)):
        mask = 0
        for i in order:
            nxt = mask | (1 << i)
            expected[:, i] += (direct[:, nxt] - direct[:, mask]) / 24
            mask = nxt
    np.testing.assert_allclose(credit, expected, rtol=1e-10)
    with pytest.raises(ValueError):
        run.contrasts(data[:8])
    with pytest.raises(ValueError):
        audit.allocate(sq[:, :8])


def test_bank():
    from benchmarks import situ_draw_inputs as si
    from benchmarks import verify_situ_streams as bench

    assert audit.ROLES == si.ROLES and audit.MODES == bench.study.MODES
    assert bench.CASES == ("mx", *audit.MODES)
    a = torch.arange(18)
    b = a + 50
    keys = torch.empty(36, dtype=torch.int64)
    for mask in range(16):
        si.fill(keys, a, b, ["situ", "o", "qkv"] * 6, mask)
        for i in range(18):
            assert keys[i] == (b if mask & (2 << (i % 3)) else a)[i]
            assert keys[18 + i] == (b if mask & 1 else a)[i]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("compiled", [False, True])
def test_gradient_roles(compiled):
    from benchmarks import masked_situ_streams as study

    schedule = study.train.SiTUSchedule(
        **json.loads((study.split.phase.ROOT / "d512" / "plans.json").read_bytes())[
            "situ"
        ]["nv"]
    )
    torch.manual_seed(741)

    def make(m, n, std):
        return (
            torch.randn(m, n, dtype=torch.bfloat16, device="cuda") * std
        ).requires_grad_()

    x, g, w = make(8192, 512, 1), make(2560, 512, 0.02), make(512, 1280, 0.02)
    dy = torch.randn_like(x)
    fixed = torch.rand((4, 128), device="cuda")
    state = torch.cuda.get_rng_state()

    def call(mode):
        def fn(x, g, w, f):
            if mode == "control":
                return study.eden.situ_eden(
                    x, g, w, schedule=schedule, rotation_size=16
                )
            return study.situ(x, g, w, schedule, mode, f)

        if compiled:
            fn = torch.compile(
                fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
        torch.cuda.set_rng_state(state)
        y = fn(x, g, w, torch.ones_like(fixed) if mode == "plain" else fixed)
        grads = torch.autograd.grad(y, (x, g, w), dy)
        assert all(t.isfinite().all() for t in (y, *grads))
        return y, torch.cuda.get_rng_state(), *grads

    with torch._dynamo.config.patch(recompile_limit=32):
        runs = {k: call(k) for k in ("control", *study.MODES)}
    ref = runs["control"]
    for vals in runs.values():
        for i in (0, 1):
            assert torch.equal(ref[i], vals[i])
    for i in (2, 3, 4):
        assert torch.equal(ref[i], runs["nn"][i])
        assert not torch.equal(ref[i], runs["nearest"][i])
    # Freezing the down dX signs changes the gate/up adjoint as well.
    assert torch.equal(ref[2], runs["fixed_dw"][2])
    assert torch.equal(ref[4], runs["fixed_dx"][4])
    assert torch.equal(runs["fixed"][2], runs["fixed_dx"][2])
    assert torch.equal(runs["fixed"][4], runs["fixed_dw"][4])
    assert not torch.equal(ref[2], runs["fixed_dx"][2])
    assert not torch.equal(ref[4], runs["fixed_dw"][4])
