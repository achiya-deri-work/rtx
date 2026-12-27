"""Recovered optimizer, expert and attention paths on SM120."""

import pytest
import torch

import rtx

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="SM120"
)
kw = {"device": "cuda", "dtype": torch.bfloat16}


@pytest.mark.parametrize("muon", [True, False])
def test_global_clip_and_head(muon):
    torch.manual_seed(714)
    m = rtx.MXFP8Attention(512, num_heads=8, head_dim=64, autotune="off", **kw)
    opt = (
        rtx.optim.Muon(m, qkv_mode="head", autotune="off")
        if muon
        else rtx.optim.AdamW(m, autotune="off")
    )
    edges = list(opt._slots)
    pp = list(m.parameters())
    for p in pp:
        p.grad = torch.randn(p.shape, device=p.device, dtype=p.dtype)
    for k in (1.0, 2.0, None):
        weights = {p: s.master.clone() for p, s in opt._slots.items()}
        grads = [p.grad.clone() for p in pp]
        total = torch.stack([g.float().norm() for g in grads]).norm()
        clip = 1 if k is None else min(1.0, k / (total + 1e-6))
        moments = {
            p: opt.state[p]
            .get("momentum_buffer" if muon else "exp_avg", torch.zeros_like(weights[p]))
            .clone()
            for p in edges
        }
        opt.step(max_grad_norm=k)
        if k is not None:
            torch.testing.assert_close(opt.last_grad_norm, total)
        for p, g in zip(pp, grads, strict=True):
            assert torch.equal(p.grad, g)
        for p in edges:
            g = p.grad.float() * clip
            buf = moments[p].lerp_(g, 0.05 if muon else 0.1)
            torch.testing.assert_close(
                opt.state[p]["momentum_buffer" if muon else "exp_avg"], buf, atol=1e-7, rtol=1e-5
            )
            if muon:
                qkv = not opt._slots[p].name.startswith("out_proj")
                r = 64 if qkv else 512
                x = g.lerp(buf, 0.95).reshape(-1, r, 512).bfloat16()
                x = x / x.norm(dim=(1, 2), keepdim=True).clamp_min(1e-7)
                for _ in range(5):
                    a = x @ x.mT
                    b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
                    x = torch.baddbmm(x, b, x, beta=3.4445)
                group = opt.param_groups[0]
                ref = weights[p] * (1 - group["lr"] * group["weight_decay"]) - x.reshape_as(
                    p
                ).float() * (group["lr"] * 0.2 * 512**0.5)
                torch.testing.assert_close(opt.state[p]["master"], ref, atol=2e-7, rtol=1e-5)
        if k == 1.0:
            opt.capture_step_()
    if muon:
        other = rtx.optim.Muon(rtx.MXFP8Attention(512, **kw), autotune="off")
        with pytest.raises(ValueError, match="checkpoint"):
            other.load_state_dict(opt.state_dict())


def test_shared_codes():
    torch.manual_seed(117)
    m = rtx.BalancedMoE(
        512,
        8,
        128,
        top_k=4,
        shared_hidden_features=512,
        backend="nvfp4_situ_eden",
        situ_square_weights=True,
        situ_rotation_size=16,
        situ_shared_rotation_size=16,
        situ_route_gradient="hidden",
        autotune="off",
        **kw,
    )
    opt = rtx.optim.Muon(m, weight_storage="nvfp4", autotune="off").enable_delayed_experts_()
    x = torch.randn(1024, 512, requires_grad=True, **kw)
    dy = torch.randn_like(x)
    joint = m._rtx_routed.joint

    def trial(policy, fn):
        joint.policy = policy
        torch.manual_seed(193)
        z = fn(x)
        return (z.detach(), *torch.autograd.grad(z, (x, *opt._slots), dy))

    for fn in (m, torch.compile(m, fullgraph=True)):
        ref = trial("separate", fn)
        test = trial("shared", fn)
        for j, (a, b) in enumerate(zip(ref, test, strict=True)):
            torch.testing.assert_close(
                a, b, atol=0, rtol=0, msg=lambda msg, j=j, fn=fn: f"{j} {fn is m} {msg}"
            )


def test_paired_qkv():
    from rtx.optim._attention import _effective, _project, fixed_attention

    torch.manual_seed(712)
    m = rtx.MXFP8Attention(512, num_heads=8, head_dim=64, autotune="off", **kw)
    with torch.no_grad():
        m.log_gain.normal_(0, 0.25)
        m.qk_weight.normal_(1, 0.25)
    opt = rtx.optim.AdamW(m, weight_storage="nvfp4", autotune="off")
    x = torch.randn(512, 512, requires_grad=True, **kw)
    t = torch.randn(512, 32, device="cuda")
    c, s = t.cos(), t.sin()
    q, k, v = _project(m, x, c, s)
    stack = m.q_proj.product.stack
    y = stack.project(x, 0, 3)
    a = y.view(512, 3, 8, 64)[:, :2].float()
    a = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + m.eps) * _effective(m)
    l, r = a.chunk(2, -1)
    ref = torch.cat(
        (l * c[:, None, None] - r * s[:, None, None], r * c[:, None, None] + l * s[:, None, None]), -1
    ).bfloat16()
    torch.testing.assert_close(v, y.chunk(3, 1)[2])
    for u, z in zip((q, k), ref.unbind(1), strict=True):
        assert (u.view_as(z) != z).float().mean() < 1e-4
    grads = tuple(torch.randn_like(t) for t in (q, k, v))
    edges = (x, m.qk_weight, m.log_gain, *stack.edges)
    torch.manual_seed(403)
    got = torch.autograd.grad((q, k, v), edges, grads)
    torch.manual_seed(403)
    expected = torch.autograd.grad((*ref.flatten(2).unbind(1), y.chunk(3, 1)[2]), edges, grads)
    for i, (u, z) in enumerate(zip(got, expected, strict=True)):
        err = (u.float() - z.float()).norm() / z.float().norm()
        assert err < (2.0e-5 if i in (1, 2) else 0.015), (i, err)
    pre = torch.nn.RMSNorm(512, eps=1e-5, device="cuda")
    out = torch.compile(fixed_attention, fullgraph=True)(m, x, s, c, 512, pre=pre)
    out.square().mean().backward()
    assert all(p.grad.isfinite().all() for p in (*opt._slots, pre.weight, x))


@pytest.mark.parametrize("storage", ["mxfp8", "nvfp4"])
def test_prenorm_schedule_reuse(storage, tmp_path):
    torch.manual_seed(992)
    a = rtx.MXFP8Attention(512, num_heads=8, head_dim=64, autotune="off", **kw)
    opt = rtx.optim.AdamW(a, weight_storage=storage, autotune="quick", autotune_cache_dir=tmp_path)
    x = torch.randn(512, 512, requires_grad=True, **kw)
    gain = torch.ones(512, device="cuda", requires_grad=True)

    def f(x):
        return rtx.optim.rmsnorm_linear(x, a, gain)

    opt.autotune_(lambda: f(x))
    search = a.q_proj.product.stack.prenorm.search
    assert search.by_shape and search.results
    y = f(x)
    baseline = rtx.optim.rmsnorm_linear(x, a, gain, autotune="off")
    torch.testing.assert_close(y, baseline, atol=0, rtol=0)
    compiled = torch.compile(f, fullgraph=True)(x)
    torch.testing.assert_close(y, compiled, atol=0, rtol=0)
    compiled.float().square().mean().backward()
    for t in (x, gain, a.q_proj.weight, a.k_proj.weight, a.v_proj.weight):
        assert t.grad.isfinite().all()
