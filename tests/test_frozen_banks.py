"""One frozen token pack for routed and shared SiTU without changing arithmetic."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx

from rtx._frozen_banks import _bank_peaks, _native_gather, shared_input
from rtx._frozen_eden import _plans
from rtx._frozen_situ import ForwardPlan, FrozenNV, FrozenShared, _input_factors
from rtx.experimental_situ_eden import _alloc, _prepare
from rtx.experimental_situ_moe import _gather, _pad

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.mark.parametrize(
    "n,k,c,shared,scatter",
    [(251, 2, 64, 1, False), (512, 2, 128, 2, True), (1, 4, 1, 2, False)],
)
@torch.inference_mode()
def test_compiler_sees_single_pack(n, k, c, shared, scatter):
    e, d, h = 8, 384 if not scatter else 512, 128

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="meta")

    def bank(cls, experts, hidden):
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.e, obj.d, obj.h, obj.panel = experts, d, hidden, 0
        obj.outer = empty(2, dtype=torch.float32)
        obj.g, obj.sg = _alloc(obj.outer, experts * hidden * 2, d)
        obj.b, obj.sb = _alloc(obj.outer, experts * d, hidden)
        return obj.eval()

    model = SimpleNamespace(
        training=False,
        routed=bank(FrozenNV, e, h),
        shared=[bank(FrozenShared, 1, 384) for _ in range(shared)],
    )
    args = (
        empty(n, d),
        empty(e, c, dtype=torch.int64),
        empty(e, c, dtype=torch.float32),
        empty(n, k, dtype=torch.int64),
    )
    route = ForwardPlan(scatter=scatter)

    def forward(*inputs):
        return shared_input(model, *inputs, route, _plans(True, 384)[0])

    graph = make_fx(forward)(*args)
    y = graph(*args)
    assert y.shape == (n, d) and y.dtype == torch.bfloat16
    ops = Counter(
        str(node.target) for node in graph.graph.nodes if node.op == "call_function"
    )
    assert ops["rtx_experimental.frozen_bank_peaks.default"] == 1
    assert ops["rtx_experimental.frozen_native_gather.default"] == int(not scatter)
    assert ops["rtx_experimental.situ_prepare.default"] == 1, ops
    assert ops["rtx_experimental.situ_product.default"] == 2 * (shared + 1)


@gpu
@torch.inference_mode()
@pytest.mark.parametrize(
    "n,d,offset",
    [(1, 128, 0), (251, 384, 1), (256, 512, 1), (512, 768, 0), (1025, 1024, 0)],
)
def test_pack_and_gather_bytes(n, d, offset):
    torch.manual_seed(711)
    raw = torch.randn(n * d + offset, device="cuda", dtype=torch.bfloat16)
    x = _pad(raw[offset:].view(n, d))
    if n > 1:
        x[0].zero_()
        x[1].mul_(128)
    scales = [torch.rand(2, device="cuda") for _ in range(3)]
    ids = torch.arange(4 * ((n + 1) // 2), device="cuda").view(4, -1)
    inv = torch.arange(2 * n, device="cuda").view(2, n).T.contiguous()
    ids.flatten()[: 2 * n] %= n
    ids.flatten()[2 * n :] = -1
    for compiled in (False, True):
        r, f = _bank_peaks(x, scales, compiled)
        for i, outer in enumerate(scales):
            a, b = _input_factors(x, outer, compiled)
            assert torch.equal(a, r) and torch.equal(b, f[i])
        args = [f[0, :1], r]
        q, s = _prepare(x, args, "linear_native_row")
        expected, rows = _prepare(x, args, "linear_input_row")
        assert q.equal(expected)
        ref = _gather(expected[:n], rows[:n], r[:n], ids, inv)
        actual = _native_gather(q, s, r, ids, inv)
        for a, b in zip(ref[:3], actual, strict=True):
            assert a.view(torch.uint8).equal(b.view(torch.uint8))
        if n % 128:
            with pytest.raises(ValueError, match="contiguous"):
                _native_gather(q[:n], s[:n], r[:n], ids, inv)


@gpu
@torch.inference_mode()
@pytest.mark.parametrize("count,square,h", [(1, True, 128), (2, False, 256)])
def test_joint_frozen_replay(count, square, h, tmp_path):
    import rtx
    from benchmarks.compare_situ_inference import capture

    torch.manual_seed(713)
    src = rtx.BalancedMoE(
        256,
        8,
        h,
        top_k=2,
        shared_hidden_features=384,
        num_shared_experts=count,
        backend="nvfp4_situ_eden",
        situ_route_gradient="hidden",
        situ_rotation_size=16,
        situ_square_weights=square,
        autotune="off",
        device="cuda",
    )
    src.router.projection_weight.normal_(0, 0.02)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=2)
    with rtx.inference(src, policy=policy, cache_dir=tmp_path) as model:
        for n in (251, 512):
            x = torch.randn(n, 256, dtype=torch.bfloat16, device="cuda")
            offsets = (
                torch.tensor([0, 121, n], device="cuda", dtype=torch.int32)
                if n == 251
                else None
            )
            ref = model(x, cu_seqlens=offsets)
            args = model.router(x, cu_seqlens=offsets)
            dense = model._shared_plans[x.device, n]
            plans = [ForwardPlan()]
            if n == 512:
                plans.append(ForwardPlan("register", True, grouped_scales=True))
            for plan in plans:
                assert torch.equal(shared_input(model, x, *args, plan, dense), ref)

            def joint(a, offsets=offsets, route=plans[-1], dense=dense):
                return shared_input(
                    model, a, *model.router(a, cu_seqlens=offsets), route, dense
                )

            def original(a, offsets=offsets):
                return model(a, cu_seqlens=offsets)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first, y = capture(original, (x,))
                second, z = capture(joint, (x,))
                for factor in (-4, 0):
                    assert y.equal(z)
                    x.mul_(factor)
                    first.replay()
                    second.replay()
                assert y.equal(z)
            torch.cuda.synchronize()
