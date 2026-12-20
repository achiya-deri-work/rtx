"""Row-scaled output in native projected CuTe attention."""

import pytest
import torch

import rtx
from rtx import _mxfp8_cute as mx
from rtx._qk_mxfp8_schedule import PLANS, candidates
from tests.test_mxfp8_self_attention import _check, cuda


def test_scratch_budget():
    def names(budget):
        ids = candidates(
            4095, 4, 2048, 64, 24, False, True, budget, hq=24, combined=True, cute=True, native_dw=True
        )
        return {PLANS[i].name for i in ids if PLANS[i].restore_o}

    n = 4096 * 24 * 64 * 2
    assert not names(n - 1)
    assert names(n) == {"cute_restore_o", "combined_cute_restore_o"}


def test_wide_head_contract():
    def layer(**kwargs):
        return rtx.MXFP8Attention(
            768,
            num_heads=12,
            num_kv_heads=3,
            head_dim=64,
            device="meta",
            config=rtx.MXFP8AttentionConfig(**kwargs),
        )

    assert layer(output_storage="mxfp8").config.output_backward == "bf16"
    for storage in ("mxfp8_square", "mxfp8_residual"):
        with pytest.raises(ValueError, match="head geometry"):
            layer(output_storage=storage)
    with pytest.raises(ValueError, match="head geometry"):
        layer(output_storage="mxfp8", output_backward="mxfp8")


@cuda
@pytest.mark.parametrize("h,hk,d", [(24, 24, 64), (12, 3, 128), (4, 1, 64), (8, 2, 128)])
def test_row_storage(h, hk, d):
    torch.manual_seed(109)
    x = torch.randn(257, h + 2 * hk, d, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 0, 1, 31, 129, 257], device="cuda", dtype=torch.int32)
    q, k, v = x.split((h, hk, hk), 1)
    plan = mx.native_plan(d, False, hq=h, hk=hk, causal=hk != h, bound=128, batch=5)
    args = (q, k, v, cu, 128, 0, hk != h, [], 1.0e-6, list(plan))
    control = mx._forward(*args)
    packed = mx._forward(*args, packed_output=True)
    if h == 4:
        torch.library.opcheck(mx._forward, args, {"packed_output": True})
    data, scales = packed[0], packed[3]
    assert data.dtype == scales.dtype == torch.uint8
    assert data.nbytes + scales.nbytes == len(x) * h * d * 33 // 32
    assert all(torch.equal(x, y) for x, y in zip(control[1:], packed[1:3] + packed[4:], strict=True))
    decoded = data.view(torch.float8_e4m3fn).float() * (scales.float() - 127).exp2().repeat_interleave(32, -1)
    _check((decoded,), (control[0],), 0.035)
    # The singleton gives an exact decoded-V oracle, with P=1.
    v8 = control[7][0].view(torch.float8_e4m3fn).float()
    expected = v8 * (control[8][0].float() - 127).exp2().repeat_interleave(32, -1)
    assert torch.equal(decoded[0], expected.repeat_interleave(h // hk, 0))


@cuda
@pytest.mark.parametrize("h,hk,d,cross", [(24, 24, 64, False), (12, 3, 128, False), (12, 3, 64, True)])
def test_projected_restore(h, hk, d, cross):
    from rtx.self_attention import _plan_key

    torch.manual_seed(24)
    cfg = rtx.MXFP8AttentionConfig(
        qkv_projection="combined", output_storage="mxfp8", max_extra_scratch_bytes=2**22
    )
    layer = rtx.MXFP8Attention(
        512, num_heads=h, num_kv_heads=hk, head_dim=d, causal=h != hk, config=cfg, device="cuda", rope=False
    )

    def sample(t):
        return torch.randn(t, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    x = sample(257)
    cu = torch.tensor([0, 0, 1, 129, 257], device="cuda", dtype=torch.int32)
    memory = sample(121) if cross else None
    kv = torch.tensor([0, 0, 0, 65, 121], device="cuda", dtype=torch.int32) if cross else None
    bound = 65 if cross else None
    args, norms = layer._prepare(x, memory, None, None, cu, 128, None, None, kv, bound, None, None, x)
    key, _ = _plan_key(args, norms, x)
    plan = rtx.MXFP8AttentionPlan(key, next(i for i, p in enumerate(PLANS) if p.name == "cute_restore_o"))

    def run(x, memory, plan):
        return layer(
            x,
            memory,
            cu_seqlens=cu,
            max_seqlen=128,
            cu_seqlens_k=kv,
            max_seqlen_k=bound,
            residual=x,
            plan=plan,
        )

    leaves = (x, *layer.parameters()) + ((memory,) if cross else ())
    dy = torch.randn_like(x)

    def collect(y):
        return (y, *torch.autograd.grad(y, leaves, dy))

    ref = collect(run(x, memory, None))
    _check(collect(run(x, memory, plan)), ref)
    compiled = torch.compile(run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    _check(collect(compiled(x, memory, plan)), ref)
