"""Verify isolated BF16 substitutions at fixed inputs and upstream derivatives."""

import pytest
import torch

from benchmarks import tail_loss_products as p


def test_policy():
    model = p.states.study.build("pre", 1, 713, device="meta")
    b = model.layers[0]
    mods = (b.self_attn.qkv_proj, b.self_attn.out_proj, b.mlp)
    before = [m.forward for m in mods]
    with p.policy(model, "vo_dw"):
        assert [m.forward != f for m, f in zip(mods, before, strict=True)] == [
            True,
            True,
            False,
        ]
    assert before == [m.forward for m in mods]
    with pytest.raises(ValueError), p.policy(model, "oops"):
        pass


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_fixed_inputs():
    old = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        run_products()
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old


def run_products():
    model = p.states.study.build("pre", 1, 713)
    b = model.layers[0]
    for role, mod, n in [
        ("v", b.self_attn.qkv_proj, 1536),
        ("o", b.self_attn.out_proj, 512),
        ("situ", b.mlp, 512),
    ]:
        x = torch.randn(
            8, 512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        dy = torch.randn(8, 512, n, device="cuda", dtype=torch.bfloat16) * 0.001
        rng = torch.cuda.get_rng_state()

        def call(case, high=False, rng=rng, mod=mod, x=x, dy=dy):
            torch.cuda.set_rng_state(rng)
            p.states.study.common(model, high)
            with p.policy(model, case):
                y = mod(x)
                grads = torch.autograd.grad(y, (x, *mod.parameters()), dy)
            return (y.detach(), *grads), torch.cuda.get_rng_state()

        nv, end = call("nv")
        bf, _ = call("nv", True)
        for mode in p.MODES:
            vals, after = call(role + "_" + mode)
            assert after.equal(end)
            for i, z in enumerate(vals):
                if ("fwd", "dx", "dw")[min(i, 2)] != mode:
                    assert z.equal(nv[i])
                elif role != "v":
                    assert z.equal(bf[i]) and not z.equal(nv[i])
                elif i == 0:
                    assert z[..., :1024].equal(nv[i][..., :1024])
                    assert z[..., 1024:].equal(bf[i][..., 1024:])
                elif i == 2:
                    assert z[:1024].equal(nv[i][:1024])
                    assert z[1024:].equal(bf[i][1024:])
                else:
                    qk, _ = call("qk_dx")
                    split, _ = call("split_dx")
                    assert not z.equal(nv[i])
                    # QK and V replacements sum to the split baseline plus
                    # the BF16 product up to partial-product BF16 rounding.
                    diff = z.float() + qk[i].float() - split[i].float() - bf[i].float()
                    assert diff.norm() / bf[i].float().norm() < 0.01
        both, r = call("all_both")
        assert r.equal(end)
        for a, c in zip(both, bf, strict=True):
            assert a.equal(c)


def test_split_control_and_independent_seed_aggregation():
    from benchmarks import report_tail_step_loss as report

    def fixture(case, value):
        return {
            "step": 500,
            "seed": 713,
            "case": case,
            "batch": 0,
            "draw": 0,
            **{k: value for k in ("actual", "linear", *report.PROBES)},
        }

    vals = {"split_dx": 2, "v_dx": 5, "o_dx": 4, "vo_dx": 12}
    paired = list(report.pair([fixture(k, vals.get(k, 0)) for k in p.CASES]))
    values = {r["case"]: r["actual"] for r in paired}
    assert (values["v_dx"], values["vo_dx"], values["o_dx"]) == (3, 10, 4)
    assert values["interaction_dx"] == 3
    rows = [
        {
            **fixture("nv", seed + draw),
            "control": "nv",
            "seed": seed,
            "batch": batch,
            "draw": draw,
        }
        for seed in range(4)
        for batch in range(4)
        for draw in range(2)
    ]
    per, summary = report.summarize(rows)
    assert len(per) == 4
    assert summary[0]["actual"] == 2
    assert summary[0]["hi"] == pytest.approx(2 + 3.182446305 * (5 / 3) ** 0.5 / 2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_situ_dW_parts():
    from benchmarks import tail_situ_parts as parts

    model = p.states.study.build("pre", 1, 713)
    mod = model.layers[0].mlp
    x = torch.randn(
        8, 512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn_like(x) * 0.001
    gu, w = mod.source.gate_up_proj.weight, mod.source.down_proj.weight
    rng = torch.cuda.get_rng_state()

    def apply(case):
        torch.cuda.set_rng_state(rng)
        with parts.policy(model, case):
            y = mod(x)
            dx, dg, dd = torch.autograd.grad(y, (x, gu, w), dy)
        return y, dx, dg, dd, torch.cuda.get_rng_state()

    y, dx, dg, dd, end = apply("nv")
    _, _, g, d, _ = apply("situ_dw")
    _, gm, dm = torch.autograd.grad(
        parts.saved_situ(x.view(-1, 512), gu, w).view_as(x), (x, gu, w), dy
    )
    for case, a, b in (("gu_dw", g, dd), ("down_dw", dg, d), ("mx_dw", gm, dm)):
        out, gx, ag, ad, after = apply(case)
        assert end.equal(after) and out.equal(y) and gx.equal(dx)
        assert ag.equal(a) and ad.equal(b)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_saved_down():
    from benchmarks import tail_saved_dw as saved
    from rtx.fp8_bwd import mxfp8_linear_backward

    model = p.states.study.build("pre", 1, 713)
    mod = model.layers[0].mlp
    x = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x) * 0.001
    gu, w = mod.source.gate_up_proj.weight, mod.source.down_proj.weight
    rng = torch.cuda.get_rng_state()
    y = mod(x)
    pre = y.grad_fn.next_functions[0][0].saved_tensors[1]
    g, u = saved.tail.unpack_pre(pre)
    z = saved.tail.decoder.situ_glu(g, u)
    dx, dg, _ = torch.autograd.grad(y, (x, gu, w), dy)
    end = torch.cuda.get_rng_state()
    _, mx = mxfp8_linear_backward(
        dy, z, w, autotune=False, config=saved.probe.s.first.B
    )
    for case, ref in (("bf16_dw", dy.T @ z), ("mx_dw", mx)):
        torch.cuda.set_rng_state(rng)
        with saved.policy(model, case):
            out = mod(x)
            gx, gg, gd = torch.autograd.grad(out, (x, gu, w), dy)
        assert end.equal(torch.cuda.get_rng_state())
        assert y.equal(out) and gx.equal(dx) and gg.equal(dg) and gd.equal(ref)
