"""Independent training references for optimizer-owned matrices on SM120."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import rtx
from rtx.optim import AdamW, Muon, _adam, _muon

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="SM120"
)
CUDA = {"device": "cuda", "dtype": torch.bfloat16}


def same(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def logical(t, split):
    return t.reshape(-1, t.shape[-2] // (2 if split else 1), t.shape[-1]).unbind()


@pytest.mark.parametrize("optimizer", [AdamW, Muon])
def test_logical_updates(optimizer):
    """Independent per-matrix Torch updates with tiny gradients and missed steps."""
    torch.manual_seed(741)
    model = rtx.BalancedMoE(
        512, 8, 128, top_k=4, shared_hidden_features=512, backend="nvfp4", autotune="off", **CUDA
    )
    opt = optimizer(model, autotune="off")
    reference = {}
    for p, slot in opt._slots.items():
        split = "gate_up" in slot.name
        assert slot.split == split
        reference[p] = [nn.Parameter(t.clone()) for t in logical(slot.master, split)]
    params = [q for group in reference.values() for q in group]
    control = (
        torch.optim.Muon(params, adjust_lr_fn="match_rms_adamw", weight_decay=0.01)
        if optimizer == Muon
        else torch.optim.AdamW(params, betas=(0.9, 0.95), foreach=False)
    )
    for i, scale in enumerate((1.0, 1e-9, 0.0, 1e-4)):
        lr = 0.0003 / (i + 1)
        opt.param_groups[0]["lr"] = control.param_groups[0]["lr"] = lr
        previous = {}
        old_control = {}
        for p, slot in opt._slots.items():
            previous[p] = slot.master.clone()
            old_control[p] = torch.stack(reference[p]).detach().view_as(p)
            missed = i == 2 and not slot.split
            p.grad = None if missed else torch.randn(p.shape, **CUDA) * scale
            for q in reference[p]:
                q.grad = None
            if not missed:
                for q, g in zip(reference[p], logical(p.grad, slot.split), strict=True):
                    q.grad = g.float()
        control.step()
        opt.step()
        for p, slot in opt._slots.items():
            if p.grad is None:
                same(previous[p], slot.master)
            for key in ("momentum_buffer",) if optimizer == Muon else ("exp_avg", "exp_avg_sq"):
                ref = torch.stack([control.state[q][key] for q in reference[p]]).view_as(p)
                # Adam's fused FMA and Torch's lerp differ at cancellations.
                torch.testing.assert_close(opt.state[p][key], ref, atol=1e-11, rtol=2e-6)
            ref = torch.stack(reference[p]).view_as(p)
            if optimizer == AdamW:
                torch.testing.assert_close(slot.master, ref, rtol=0, atol=2e-7)
            else:
                # Batched BF16 reductions can round differently from per-matrix mm.
                delta = slot.master - previous[p]
                target = ref - old_control[p]
                diff = (delta - target).norm()
                assert diff <= 0.04 * target.norm() + 1e-7, (slot.name, i, diff, target.norm())
        for unit in opt._units:
            fresh = unit.pack(*(opt.state[p]["master"].bfloat16() for p in unit.edges))
            for published, rebuilt in zip(unit.data, fresh, strict=True):
                same(published.view(torch.uint8), rebuilt.view(torch.uint8))


@pytest.mark.parametrize("optimizer", [AdamW, Muon])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fallback_optimizer_precision(optimizer, dtype):
    def build():
        return nn.ModuleList(
            [
                rtx.MXFP8Linear(512, 512, autotune="off", **CUDA),
                nn.RMSNorm(512, device="cuda", dtype=dtype),
            ]
        )

    m = build()
    opt = optimizer(m, autotune="off")
    ref = nn.Parameter(m[1].weight.float().detach().clone())
    control = torch.optim.AdamW([ref], lr=0.0003, betas=(0.9, 0.95))
    for i in range(6):
        if i == 3:
            model, optstate = copy.deepcopy((m.state_dict(), opt.state_dict()))
            m = build()
            m.load_state_dict(model)
            opt = optimizer(m, autotune="off")
            opt.load_state_dict(optstate)
        p = m[1].weight
        p.grad = (torch.randn_like(p.float()) * (1e-7 if i < 3 else 1)).to(dtype)
        ref.grad = p.grad.float()
        opt.step()
        control.step()
        st = opt.state[p]
        assert all(v.dtype == torch.float32 for v in st.values())
        same(st.get("master", p), ref)
        same(p, ref.to(dtype))
        for k in ("step", "exp_avg", "exp_avg_sq"):
            same(st[k], control.state[ref][k])
    bad = copy.deepcopy(opt.state_dict())
    bad["state"][bad["param_groups"][1]["params"][0]]["exp_avg_sq"] = st["exp_avg_sq"].bfloat16()
    with pytest.raises(ValueError, match="fallback"):
        opt.load_state_dict(bad)


@pytest.mark.parametrize("optimizer", [AdamW, Muon])
def test_dynamic_control_and_accumulation(optimizer):
    """Dynamic forward and backward plus the identical update math, without packed state."""
    torch.manual_seed(881)

    def build():
        return nn.Sequential(
            rtx.MXFP8Linear(512, 512, autotune="off", **CUDA),
            rtx.NVFP4MLP(512, 512, autotune="off", **CUDA),
        )

    fresh, owned = build(), build()
    owned.load_state_dict(fresh.state_dict())
    opt = optimizer(owned, autotune="off")
    group = opt.param_groups[0]
    controls = [
        (SimpleNamespace(master=p.detach().float(), split="gate_up" in name), {}, p)
        for name, p in fresh.named_parameters()
    ]
    for accumulation in (1, 2, 4, 8):
        opt.zero_grad(set_to_none=False)
        fresh.zero_grad(set_to_none=False)
        for j in range(accumulation):
            x = torch.randn(1024, 512, requires_grad=True, **CUDA)
            other = x.detach().requires_grad_()
            dy = torch.randn(512, 1024, **CUDA).T
            a = fresh(x)
            b = checkpoint(owned, other, use_reentrant=False) if j % 2 else owned(other)
            same(a, b)
            a.backward(dy)
            b.backward(dy)
            same(x.grad, other.grad)
        for model in (fresh, owned):
            norm = nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            if model is fresh:
                expected = norm
            else:
                same(norm, expected)
        with torch.no_grad():
            for (slot, state, p), q in zip(controls, owned.parameters(), strict=True):
                same(p.grad, q.grad)
                result = (
                    _muon(slot, state, p.grad, group)
                    if optimizer == Muon
                    else _adam(slot, state, p.grad, group, {})
                )
                p.copy_(result)
        opt.step()
        for (slot, state, p), q in zip(controls, owned.parameters(), strict=True):
            same(slot.master, opt.state[q]["master"])
            for k, v in state.items():
                same(v, opt.state[q][k])
        same(fresh.state_dict(), owned.state_dict())
        if accumulation == 1:
            opt.capture_step_()
    opt.zero_grad(set_to_none=True)
    with pytest.raises(RuntimeError, match="gradient buffers"):
        opt.step()


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("window", [(-1, -1), (12, 7)])
def test_dynamic_attention_and_gradients(cross, window):
    """Same native attention and BF16 O boundary, all four weights packed from scratch."""
    from rtx import _mxfp8_cute as mx
    from rtx.fp8 import mxfp8_linear

    torch.manual_seed(436)
    config = rtx.MXFP8AttentionConfig(window_size=window)
    a, b = (rtx.MXFP8Attention(512, config=config, **CUDA) for _ in range(2))
    with torch.no_grad():
        a.log_gain.normal_(std=0.2)
        a.qk_weight.normal_(mean=1.0, std=0.1)
    b.load_state_dict(a.state_dict())
    AdamW(b, autotune="off")
    x = torch.randn(1024, 512, requires_grad=True, **CUDA)
    other = x.detach().requires_grad_()
    dy = torch.randn_like(x)
    cu = torch.arange(0, 1025, 64, device="cuda", dtype=torch.int32)
    phase = torch.randn(1024, 32, device="cuda")
    sk, ck = phase.sin(), phase.cos()
    inputs = {"cu_seqlens": cu, "max_seqlen": 64, "sin": sk, "cos": ck}
    tables = (a.qk_weight, a.log_gain, sk, ck)
    weights = [p.weight for p in (a.q_proj, a.k_proj, a.v_proj)]
    if cross:
        mem = torch.randn(512, 512, requires_grad=True, **CUDA)
        angle = torch.randn(512, 32, device="cuda")
        inputs.update(
            memory=mem.detach().requires_grad_(),
            cu_seqlens_k=cu // 2,
            max_seqlen_k=32,
            sin_k=angle.sin(),
            cos_k=angle.cos(),
        )
        tables += inputs["sin_k"], inputs["cos_k"]
        q = mxfp8_linear(x, weights[0], autotune="off")
        k, v = mxfp8_linear(mem, torch.cat(weights[1:]), autotune="off").chunk(2, dim=-1)
    else:
        q, k, v = mxfp8_linear(x, torch.cat(weights), autotune="off").chunk(3, dim=-1)
    plan = mx.native_plan(64, True, hk=8, hq=8, bound=64, batch=16, window=window)
    output = mx._apply(
        *(t.view(-1, 8, 64) for t in (q, k, v)),
        cu,
        64,
        0,
        False,
        a.eps,
        tuple(plan),
        inputs.get("cu_seqlens_k"),
        inputs.get("max_seqlen_k", 0),
        *tables,
        window=window,
    )
    y = mxfp8_linear(output.flatten(1), a.out_proj.weight, autotune="off")
    z = b(other, **inputs)
    same(y, z)
    y.backward(dy)
    z.backward(dy)
    for name, p in a.named_parameters():
        same(p.grad, b.get_parameter(name).grad)
    same(x.grad, other.grad)
    if cross:
        same(mem.grad, inputs["memory"].grad)


@pytest.mark.parametrize("backend", ["mxfp8", "nvfp4", "nvfp4_situ_eden"])
def test_router_shared_and_routed(backend):
    from rtx.optim._experts import mx_config

    torch.manual_seed(175)

    def build():
        return rtx.BalancedMoE(
            512,
            8,
            128,
            top_k=4,
            shared_hidden_features=512,
            backend=backend,
            autotune="off",
            config=mx_config() if backend == "mxfp8" else None,
            **CUDA,
        )

    a, b = build(), build()
    b.load_state_dict(a.state_dict())
    opt = AdamW(b, autotune="off")
    for _ in range(2):
        x = torch.randn(1024, 512, **CUDA, requires_grad=True)
        dy = torch.randn_like(x)

        def obs(m, x=x, dy=dy):
            m.zero_grad()
            z = x.detach().requires_grad_()
            y = m(z)
            y.backward(dy)
            out = {"output": y, "dx": z.grad}
            for name, p in m.named_parameters():
                if ".projections." not in name:
                    out[name] = p.grad
            for name, mod in m.named_modules():
                if hasattr(mod, "projections"):
                    out[name + ".weight"] = torch.cat([p.grad for p in mod.parameters()]).view_as(
                        mod.weight
                    )
            return out

        rng = torch.cuda.get_rng_state()
        before = obs(a)
        torch.cuda.set_rng_state(rng)
        after = obs(b)
        same(before, after)
        assert all(t is not None and t.isfinite().all() for t in after.values())
        opt.step()
        a.load_state_dict(b.state_dict())


@pytest.mark.parametrize("layer", [rtx.MXFP8Linear, rtx.NVFP4Linear])
def test_axes_bytes_against_block_reference(layer):
    from rtx import fp4

    torch.manual_seed(914)
    model = layer(512, 256, autotune="off", **CUDA)
    with torch.no_grad():
        model.weight[::4].mul_(2.0**-12)
        model.weight[1::4].mul_(128.0)
        model.weight[:32, :32].zero_()
    opt = AdamW(model, autotune="off")
    for _ in range(2):
        unit = opt._units[0]
        q, s, tq, ts, *outer = unit.data
        w = opt.state[model.weight]["master"].bfloat16()
        checks = [(w.T, tq, ts)]
        if layer == rtx.MXFP8Linear:
            checks.append((w, q, s))
        elif unit.region:
            # Compare one-sided publication with the original dual-operand
            # activation + weight kernel, including the FP32 regional factors.
            c = fp4._resolve_forward_config(unit.region)
            n, k = w.shape
            quant = fp4.compile_nvfp4_jit_region_dual_quant(
                n,
                n,
                k,
                c.quant,
                c.x_scale_region_rows,
                c.weight_scale_region_rows,
                c.tensor_scale_mode,
                c.region_amax_load_bits,
                c.region_amax_unroll,
                c.region_waves,
                c.region_order,
                c.region_ownership,
                False,
            )
            a, b = torch.empty_like(q), torch.empty_like(s)
            fx = (n + c.x_scale_region_rows - 1) // c.x_scale_region_rows
            f = outer[0].new_empty(fx + outer[0].numel())
            quant(torch.randn_like(w), w, torch.empty_like(a), a, torch.empty_like(b), b, f)
            same(q, a)
            same(s.view(torch.uint8), b.view(torch.uint8))
            same(outer[0], f[fx:])
        else:
            data = fp4.quantize_nvfp4(w)
            same(q, data.qdata)
            same(s.view(torch.uint8), data.scale.view(torch.uint8))
            same(outer[0], fp4.nvfp4_tensor_scale(data).reshape(1))
        for source, values, scales in checks:
            x = source.float().reshape(source.size(0), -1, 32)
            peak = x.abs().amax(dim=-1)
            exponent = torch.ceil(torch.log2(peak.clamp_min(2.0**-119) / 448)).clamp(-127, 127)
            expected = (x / torch.exp2(exponent[..., None])).to(torch.float8_e4m3fn).reshape_as(source)
            same(values.view(torch.uint8), expected.view(torch.uint8))
            mask = peak != 0
            same(scales.view(torch.uint8).reshape_as(peak)[mask], (127 + exponent)[mask].byte())
        model.weight.grad = torch.randn_like(w)
        opt.step()


def test_rng_restore_and_stale_accumulation():
    from rtx.experimental_eden_layers import EdenProjection

    torch.manual_seed(327)
    m = EdenProjection(nn.Parameter(torch.randn(512, 512, **CUDA) * 0.02), gradient_policy="direct")
    opt = AdamW(m, autotune="off")
    x = torch.randn(1024, 512, requires_grad=True, **CUDA)
    dy = torch.randn_like(x)

    def once(recompute):
        y = checkpoint(m, x, use_reentrant=False) if recompute else m(x)
        return y, *torch.autograd.grad(y, (x, m.weight), dy)

    state = torch.cuda.get_rng_state()
    y, dx, dw = once(False)
    after = torch.cuda.get_rng_state()
    assert not torch.equal(state, after)
    torch.cuda.set_rng_state(state)
    same((y, dx, dw), once(True))
    same(after, torch.cuda.get_rng_state())
    z, dx2, dw2 = once(False)
    same(y, z)
    assert not torch.equal(dx, dx2) and not torch.equal(dw, dw2)
    old = m(x)
    opt.step()
    old.backward(dy)
    assert "step" not in opt.state[m.weight]
    opt.step()
    assert opt.state[m.weight]["step"] == 1
