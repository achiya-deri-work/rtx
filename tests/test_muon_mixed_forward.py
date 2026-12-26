import pytest
import torch

from benchmarks import muon_mixed_forward as mixed
from benchmarks.direct_scale_probe import projection as reference
from benchmarks.train_eden_projection import Projection


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("n", [1536, 512])
def test_slices_and_draws(compiled, n):
    torch.manual_seed(912)
    x = torch.randn(
        8, 512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    w = (torch.randn(n, 512, device="cuda", dtype=x.dtype) * 0.02).requires_grad_()
    dy = torch.randn(8, 512, n, device="cuda", dtype=x.dtype)
    with torch.no_grad():
        a = reference(x, w, mode="base", reserve=False)
        b = Projection(
            torch.nn.Linear(512, n, bias=False, device="meta"),
            "mx",
            stack=True,
            tokens=4096,
        )
        b.weight = torch.nn.Parameter(w)
        b = b(x)

    def layer(x, w, mode):
        if mode == "base":
            return reference(x, w, mode="base", reserve=False)
        return mixed.projection(x, w, mode)

    if compiled:
        torch.compiler.reset()
        layer = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
    state = torch.cuda.get_rng_state()
    for mode in ("base", *mixed.MODES):
        torch.cuda.set_rng_state(state)
        y = layer(x, w, mode)
        for label, z, control, corrected in zip(
            "qkv" if n == 1536 else "o",
            y.split(512, -1),
            a.split(512, -1),
            b.split(512, -1),
            strict=True,
        ):
            assert torch.equal(
                z,
                corrected if mode != "base" and label in mixed.ROLES[mode] else control,
            )
        grads = torch.autograd.grad(y, (x, w), dy)
        if mode == "base":
            expected = grads
            end = torch.cuda.get_rng_state()
        else:
            assert all(torch.equal(u, v) for u, v in zip(grads, expected, strict=True))
            assert torch.equal(end, torch.cuda.get_rng_state())


def test_complete_step_sampling(monkeypatch):
    from benchmarks import profile_muon_mixed as timing

    for reverse in (True, False):
        gaps = []
        monkeypatch.setattr(timing.time, "sleep", gaps.append)
        pairs = {k: {"base": 1.0, k: 2.0} for k in timing.CASES}
        result = timing.samples(pairs, reverse, float)
        assert gaps == [4, 4, 4]
        for k in pairs:
            rows = [r for r in result["samples"] if r["pair"] == k]
            assert [r["arm"] for r in rows] == [
                k if (c == "B") ^ reverse else "base" for c in "".join(timing.ORDERS)
            ]
            assert result["stats"][k]["groups"] == [2.0] * 4


def test_hadamard_and_four_of_six():
    from benchmarks.probe_hadamard_six import candidate, compare, rotate

    g = torch.Generator().manual_seed(17)
    x = torch.randn(32, 512, generator=g)
    mask = torch.randint(65536, (32,), generator=g)
    r = rotate(x, mask)
    torch.testing.assert_close(r @ r.T, x @ x.T, atol=0.0003, rtol=1e-5)
    for v in (x, r):
        a = v.reshape(-1, 16)
        q = torch.stack([candidate(a, i, 2**-7) for i in (6, 4)])
        choice = (q - a).square().sum(-1).argmin(0)
        best = q[choice, torch.arange(len(a))]
        _, row = compare(v, best, 2**-7)
        assert 0 < row["four"] < len(a)
        assert row["sse6"] > row["sse46"]
        assert row["mismatches"] == 0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_scale_below_midpoint(device):
    from benchmarks.probe_hadamard_six import candidate

    a = torch.tensor([[1.7812498807907104]], device=device)
    # A rounded reciprocal would send this to the other side of the E4M3 tie.
    assert candidate(a, 6, 2**-7).item() == 1.6875
