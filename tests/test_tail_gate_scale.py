"""Check the optional gate/up E4M3 neighborhood decisions independently."""

import pytest
import torch

from benchmarks import tail_gate_scale as grid
from benchmarks.reference_ms_eden import fp4_rne
from rtx import experimental_situ_eden as eden


def test_dispatch():
    k = grid.kernels
    assert k.prepare is grid.original
    with grid.packing("full", "w"):
        assert type(k.prepare("linear_gu_row")) is grid.Grid
        for mode in ("linear_native_row", "linear_down_row", "partner_z"):
            assert k.prepare(mode) is grid.original(mode)
        assert k.prepare("linear_gu_row") != grid.factory("selected", "linear_gu_row")
    assert k.prepare is grid.original
    with pytest.raises(ValueError), grid.packing("bogus"):
        pass


def scales(s):
    m, b = s.shape
    return (
        s.view(torch.uint8)
        .view(m // 128, b // 8, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(m, b, 1)
    )


def error(x, code, outer):
    step = code.view(torch.float8_e4m3fn).float() * outer
    v = fp4_rne(x * step.reciprocal())
    return (x - v * step).square().sum(-1, keepdim=True), v


def best_scale(x, outer, choice):
    peak = x.abs().amax(-1, keepdim=True)

    def code(n):
        return (
            (peak / (n * outer))
            .clamp(2**-6, 448)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )

    c6, c4 = code(6), code(4)
    best = error(x, c6, outer)[0]
    loss = error(x, c4, outer)[0]
    win = torch.where(loss < best, c4, c6)
    best = torch.minimum(best, loss)
    bases = {6: c6, 4: c4, 0: win}
    for key, offset in grid.POLICIES[choice]:
        c = (bases[key].int() + offset).clamp(8, 126).byte()
        loss = error(x, c, outer)[0]
        win = torch.where(loss < best, c, win)
        best = torch.minimum(loss, best)
    return best, win


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@cuda
@pytest.mark.parametrize("mode", grid.MODES)
def test_packed_bytes(mode):
    torch.manual_seed(173)
    x = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
    x[:4] = 0
    x[4] *= 1e-5
    x[5] *= 256
    x[6, 0] = 40
    r = torch.ones(256, device="cuda")
    if mode == "linear_native_row":
        r[8::2] = 2
    outer = torch.tensor([1 / 128], device="cuda")
    args = [outer, r]
    orig, orig_s = eden._prepare(x, args, mode)
    u = x.float() / r[:, None]
    if mode == "linear_gu_row":
        u = torch.stack(u.chunk(2), dim=1).flatten(0, 1)
    blocks = u.view(256, -1, 16)
    baseline = error(blocks, scales(orig_s), outer)[0]
    for choice in grid.POLICIES:
        with grid.packing(choice):
            q, s = eden._prepare(x, args, mode)
        best, win = best_scale(blocks, outer, choice)
        code = scales(s)
        assert ((8 <= code) & (code <= 126)).all()
        loss, values = error(blocks, code, outer)
        raw = torch.stack((q & 15, q >> 4), dim=-1).reshape_as(values)
        mag = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")[
            (raw & 7).long()
        ]
        assert torch.where(raw < 8, mag, -mag).equal(values)
        # Only mathematically tied candidates can differ by accumulation order.
        assert loss.equal(best)
        assert code.equal(win)
        assert (loss <= baseline).all() and loss.sum() < baseline.sum()
    restored, restored_s = eden._prepare(x, args, mode)
    assert restored.equal(orig) and scales(restored_s).equal(scales(orig_s))


@cuda
def test_gate_only_and_draws():
    from benchmarks import probe_tail_gate_gain as gain

    model = gain.probe.study.build("pre", 1, 713)
    mlp = model.layers[0].mlp
    weights = tuple(mlp.parameters())
    x = torch.randn(4096, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x) * 0.001
    rng = torch.cuda.get_rng_state()

    def step(case):
        torch.cuda.set_rng_state(rng)
        with gain.policy(None, case):
            y = mlp(x)
            saved = y.grad_fn.next_functions[0][0].saved_tensors
            grads = torch.autograd.grad(y, (x, *weights), dy)
        assert all(torch.isfinite(v).all() for v in (y, *grads))
        return y.detach(), saved, grads, torch.cuda.get_rng_state()

    y, nv, _, end = step("nv")
    packed, raw, _, control = step("full_xw")
    scaled, new, first, after = step("full12")
    repeat, _, second, last = step("full12")
    assert all(t.equal(end) for t in (control, after, last))
    assert not scaled.equal(packed) and not packed.equal(y)
    assert repeat.equal(scaled)
    assert all(a.equal(b) for a, b in zip(first, second, strict=True))
    # r, preactivations, X, gate/up, down, and Z. Each packed operand has
    # payload, E4M3 scale bytes and outer factor.
    assert len(new) == 14
    for i in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13):
        assert raw[i].view(torch.uint8).equal(new[i].view(torch.uint8))
    for i in (0, 4, 7, 8, 9, 10, 13):
        assert nv[i].view(torch.uint8).equal(new[i].view(torch.uint8))
    for i in (1, 2, 3, 5, 6, 11, 12):
        assert not nv[i].view(torch.uint8).equal(new[i].view(torch.uint8))
    expected = raw[1].float() * 1.012
    assert (new[1].float() - expected).norm() / expected.norm() < 0.004
    assert step("nv")[0].equal(y)
