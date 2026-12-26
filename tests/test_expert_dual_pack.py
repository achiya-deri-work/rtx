"""Tests for the NVFP4 expert weight and product formats."""

import pytest
import torch

sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_saved_panel_lifetimes():
    from rtx._moe_execution import layout, plan
    from rtx._nvfp4_moe import _config

    for shape in [
        (4096, 512, 32, 512, 4, 128),
        (30720, 768, 60, 2048, 4, 256),
        (25600, 1024, 100, 1024, 4, 256),
    ]:

        def info(suffix, case=shape):
            key, types, sizes, views, outputs = layout(
                case, _config(4), "nvfp4_backward_panels" + suffix
            )
            return (
                [s[1] for s in plan(key)[0].steps],
                sum(t.itemsize * n for t, n in zip(types, sizes, strict=True)),
                [views[i][:2] for i in outputs],
            )

        dense, size, ref = info("")
        for mode in ("_saved_weights", "_saved_product"):
            steps, usage, results = info(mode)
            assert steps == dense[1:] and usage < size and ref == results


@sm120
@pytest.mark.parametrize("cols,rows", [(128, 256), (768, 512), (1024, 256)])
def test_bytes(cols, rows):
    from rtx._nvfp4_expert_dual import dual_pack
    from rtx.configs.nvfp4 import NVFP4QuantConfig
    from rtx.fp4 import _outer_tensor_scale
    from rtx.kernels.mxfp8_moe_saved import compile_prepare
    from rtx.runtime import load_kernel_symbol

    torch.manual_seed(702)
    e = 4
    x = torch.randn(e, rows, cols, dtype=torch.bfloat16, device="cuda")
    x[0, :32] = 0
    x[1].mul_(2**-10)
    x[2, 8:16].mul_(32)
    factor = _outer_tensor_scale(x, "power2")
    a, b, xt, sxt = dual_pack(x, factor)
    aq, bq = torch.empty_like(a), torch.empty_like(b)
    cfg = NVFP4QuantConfig(
        scale_layout="mma128", values_per_lane=8, load_bits=128, packed_store_bits=32
    )
    load_kernel_symbol("nvfp4_quant", "compile_nvfp4_quant")(e * rows, cols, cfg)(
        x.flatten(0, 1), aq, bq, factor
    )
    assert torch.equal(a, aq)
    assert torch.equal(b.view(torch.uint8), bq.view(torch.uint8))
    # Identity routing gives the normal dW packer the same expert rows.
    n = e * rows
    ids = torch.arange(n, device="cuda").view(e, rows)
    ix = torch.empty((n, 1), device="cuda", dtype=torch.int32)
    buffers = [
        x.new_empty(s, dtype=torch.uint8) for s in [n * cols, n * cols // 32] * 3
    ]
    compile_prepare(n, cols, e, rows, 1, rows, False)(
        x,
        x.float(),
        ids,
        ids.view(-1, 1),
        x.new_ones((e, rows), dtype=torch.float32),
        ix,
        *buffers,
    )
    assert torch.equal(xt.view(torch.uint8).flatten(), buffers[-2])
    assert torch.equal(sxt.flatten(), buffers[-1])


@sm120
@pytest.mark.parametrize("save", [True, False])
def test_compiled_adjoints(save):
    from rtx._nvfp4_expert_dual import DualExperts
    from rtx._nvfp4_moe import prepared
    from rtx.routing import BalancedRouting

    torch.manual_seed(701)
    n, d, e, c, k, h = 4096, 512, 32, 512, 4, 128
    inv = torch.randperm(e * c, device="cuda").view(n, k)
    ids = (inv.flatten().argsort() // k).view(e, c)
    ids[:, 127::128] = -1
    inv[::91, 0] = -1

    def ref(x, gu, down, w):
        return prepared(x, gu, down, BalancedRouting(ids, w, inv), "amax", "silu")

    def candidate(x, gu, down, w):
        return DualExperts.apply(x, gu, down, ids, w, inv, save)

    def compile_one(fn):
        return torch.compile(
            fn,
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False, "emulate_precision_casts": True},
        )

    def bf(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()

    first, second = compile_one(ref), compile_one(candidate)
    batches = []
    for _ in range(2):
        args = (
            bf(n, d),
            bf(e, 2 * h, d),
            bf(e, d, h),
            torch.rand(e, c, device="cuda", requires_grad=True),
        )
        batches.append((args, first(*args), second(*args)))
    for args, a, b in reversed(batches):
        dy = torch.randn_like(a)
        assert torch.equal(a, b)
        for x, y in zip(
            torch.autograd.grad(a, args, dy),
            torch.autograd.grad(b, args, dy),
            strict=True,
        ):
            assert torch.equal(x, y) and x.isfinite().all()


def test_policy_admits_only_budgeted_full_training_panels():
    from dataclasses import replace

    from rtx import AutotunePolicy
    from rtx.autotune.nvfp4_experts import candidates

    cfg = AutotunePolicy(allow_saved_moe=True)
    small = (4096, 512, 32, 512, 4, 128)
    large = (30720, 768, 60, 2048, 4, 256)

    def options(shape=small, policy=cfg, mode="amax", phase="train", cap=(12, 0)):
        return candidates(shape, policy, mode=mode, phase=phase, capability=cap)

    assert options() == {"current": 0}
    assert options(large) == {"current": 0, "recompute": -26419200}
    wide = replace(cfg, max_extra_saved_bytes=4456448)
    assert options(policy=wide) == {
        "current": 0,
        "recompute": 2293760,
        "packed": 4456448,
    }
    for result in (
        options(large, mode="four_over_six"),
        options(large, phase="forward"),
        options(large, cap=(12, 1)),
        options(large, replace(cfg, allow_saved_moe=False)),
        options(large, replace(cfg, max_trials=1)),
        options((4096, 512, 32, 544, 4, 128), wide),
    ):
        assert result == {"current": 0}


@sm120
def test_preflight_and_cache(tmp_path):
    import rtx
    from rtx.routing import BalancedRouting

    torch.manual_seed(701)
    n, d, e, c, k, h = 4096, 512, 32, 512, 4, 128
    inv = torch.randperm(e * c, device="cuda").view(n, k)
    ids = (inv.flatten().argsort() // k).view(e, c)
    route = BalancedRouting(ids, torch.rand(e, c, device="cuda"), inv)
    x = torch.randn(n, d, dtype=torch.bfloat16, device="cuda")
    model = rtx.BalancedMoE(
        d,
        e,
        h,
        top_k=k,
        shared_hidden_features=256,
        num_shared_experts=0,
        backend="nvfp4",
        autotune="off",
        device="cuda",
    )
    policy = rtx.AutotunePolicy(
        allow_saved_moe=True, max_extra_saved_bytes=64 << 20, max_seconds=150
    )

    def tune():
        return model.autotune_experts_(
            x, route=route, tuning_policy=policy, output_dir=tmp_path, progress=print
        )

    result = tune()
    assert set(result.timings_ms) == {"current", "packed", "recompute"}
    assert not result.cache_hit and result.config in result.timings_ms
    assert (
        model._nvfp4_plans.get((x.device, n, c, 0, "amax"), "current") == result.config
    )
    assert not x.requires_grad and all(p.grad is None for p in model.parameters())
    again = tune()
    assert again.cache_hit and again.config == result.config
    # Check the actual module path with live routing and inference fallback.
    x.requires_grad_()
    key = (x.device, n, c, 0, "amax")
    model._nvfp4_plans[key] = "recompute"
    compiled = torch.compile(
        model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    output = compiled(x)
    dx = torch.autograd.grad(output, x, torch.ones_like(output))[0]
    assert dx.isfinite().all()
    with torch.no_grad():
        expected = model(x)
    torch.testing.assert_close(output, expected, atol=0.002, rtol=0.01)
