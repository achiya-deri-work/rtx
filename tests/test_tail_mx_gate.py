"""D512 mixed MXFP8 gate and NVFP4 adjoint research checks."""

from unittest.mock import patch

import pytest
import torch

from benchmarks import tail_mx_gate as gate
from benchmarks import tail_precision as study
from benchmarks.eden_qkv_source import decode
from benchmarks.reference_ms_eden import fp4_rne

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="HOME SM120",
)
tail = gate.tail


def test_scope():
    assert tail.MLP.forward is gate.original
    with gate.policy():
        assert tail.MLP.forward is gate.forward
    assert tail.MLP.forward is gate.original
    with pytest.raises(ValueError):
        gate.check(torch.empty(1), torch.empty(1))


def mx_decode(x):
    blocks = x.float().view(-1, 16, 32)
    step = 2.0 ** (
        (blocks.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-30).log2().ceil()
    )
    return ((blocks / step).to(torch.float8_e4m3fn).float() * step).flatten(1)


@cuda
@torch.no_grad()
def test_fused():
    torch.manual_seed(725)
    x = torch.randn(4096, 512, dtype=torch.bfloat16, device="cuda")
    x[:8].zero_()
    x[8:16] *= 32
    gu = torch.randn(2560, 512, dtype=x.dtype, device=x.device) * 0.02
    pre, q, s = gate.mx_gate(x, gu)
    assert torch.cat(tail.unpack_pre(pre), 1).equal(tail.mx(x, gu))
    g, u = (mx_decode(x) @ mx_decode(gu).T).chunk(2, 1)
    v = 100 * (g * 0.25).tanh() * g.sigmoid() * (u / 25).tanh()
    z = v.view(-1, 16)
    peak = z.abs().amax(-1, keepdim=True)

    def approx(d):
        scale = (peak * 16 / d).clamp(2**-6, 448).to(torch.float8_e4m3fn).float() / 16
        return fp4_rne(z / scale) * scale

    a, b = approx(6), approx(4)
    expected = torch.where(
        (a - z).square().sum(1, True) <= (b - z).square().sum(1, True), a, b
    )
    actual = decode(q, s, 1 / 16).float().view_as(z)
    # tanh, sigmoid and reductions differ in rounding near 4/6 ties.
    assert (expected != actual).float().mean() < 1e-4
    assert (actual - z).norm() / z.norm() < 0.1
    assert torch.count_nonzero(actual[: 8 * 80]) == 0


@cuda
def test_consumers():
    m = study.build("pre", 1, 713).layers[0].mlp
    x = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x) * 0.001
    rng = torch.cuda.get_rng_state()

    def step():
        torch.cuda.set_rng_state(rng)
        y = m(x)
        saved = y.grad_fn.next_functions[0][0].saved_tensors
        grads = torch.autograd.grad(y, (x, *m.parameters()), dy)
        assert all(t.isfinite().all() for t in (y, *grads))
        return y, grads, saved, torch.cuda.get_rng_state()

    old, old_g, nv, end = step()
    with gate.policy():
        new, new_g, mx, after = step()
        m.mode = "bf16"
        assert m(x).equal(m.source(x))
        m.mode = "fixed"
    assert end.equal(after) and not old.equal(new)
    assert len(nv) == len(mx) == 14
    for i, (a, b) in enumerate(zip(nv, mx, strict=True)):
        assert a.view(torch.uint8).equal(b.view(torch.uint8)) == (i not in (1, 11, 12))
    # Substitute preactivation and Z into the unmodified layer independently.
    # dX and dGU should depend only on preactivation, dDown only on Z.
    original = gate.eden._mm
    for change_pre in (True, False):

        def project(*args, change_pre=change_pre, **kwargs):
            if len(args) > 3 and args[3] == "gate_tma_row":
                pre, z = (mx, nv) if change_pre else (nv, mx)
                return pre[1], z[11], z[12]
            return original(*args, **kwargs)

        with patch.object(gate.eden, "_mm", project):
            out, g, _, final = step()
        assert final.equal(end)
        assert out.equal(old if change_pre else new)
        for i, (a, b) in enumerate(zip(old_g, new_g, strict=True)):
            assert not a.equal(b)
            assert g[i].equal(b if (i < 2) == change_pre else a)


@cuda
def test_vo_only():
    from benchmarks import tail_mixed_study as mixed

    model = study.build("pre", 1, 713)
    att = model.layers[0].self_attn
    x = torch.randn(
        8, 512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    for mod in (att.qkv_proj, att.out_proj):
        t = mod(x)
        dy = torch.randn_like(t)
        state = torch.cuda.get_rng_state()
        g = torch.autograd.grad(t, (x, mod.weight), dy)
        end = torch.cuda.get_rng_state()
        for case in ("vo", "both"):
            torch.cuda.set_rng_state(state)
            with mixed.policy(None, case):
                y = mod(x)
                gg = torch.autograd.grad(y, (x, mod.weight), dy)
                assert torch.cuda.get_rng_state().equal(end)
                assert all(a.equal(b) for a, b in zip(g, gg, strict=True))
                assert y[..., :-512].equal(t[..., :-512])
                assert not y[..., -512:].equal(t[..., -512:])
                ref = tail.mx(x.view(-1, 512), mod.weight[-512:])
                assert y[..., -512:].equal(ref.view_as(x))
                study.common(model, True)
                assert mod(x).equal(torch.nn.functional.linear(x, mod.weight))
                study.common(model, False)
            assert mod(x).equal(t)


@cuda
def test_fullgraph_replay():
    from benchmarks.compare_situ_backward import capture
    from benchmarks.profile_tail_gate import compiled_peaks

    with torch.cuda.stream(torch.cuda.Stream()):
        mod = study.build("pre", 1, 713).layers[0].mlp
        x = torch.randn(
            4096, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        args = (x, mod.source.gate_up_proj.weight, mod.source.down_proj.weight)
        dy = torch.randn_like(x) * 0.001

        def fn(x, gu, w):
            return gate.Mixed.apply(x, gu, w, mod.plan)

        f, b, y, g = capture(fn, args, dy)
        for _ in range(2):
            with torch.no_grad():
                x.normal_()
                dy.normal_(std=0.001)
                with patch.object(gate.eden, "_peaks", compiled_peaks):
                    expected = fn(*args)
            state = torch.cuda.get_rng_state()
            f.replay()
            b.replay()
            assert y.equal(expected)
            old = [v.clone() for v in g]
            assert all(v.isfinite().all() for v in old)
            f.replay()
            b.replay()
            assert all(not a.equal(b) for a, b in zip(old, g, strict=True))
            torch.cuda.set_rng_state(state)
            f.replay()
            b.replay()
            assert all(a.equal(b) for a, b in zip(old, g, strict=True))
