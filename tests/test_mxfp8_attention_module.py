"""One projected layer can switch between self and cross without changing weights."""
import pytest
import torch
import rtx
from tests.test_mxfp8_self_attention import _case, _check, cuda


def test_memory_contract():
    layer = rtx.MXFP8Attention(512, kv_dim=384, device="meta", rope=False)
    x = torch.empty(8, 512, device="meta")
    kw = dict(cu_seqlens=torch.empty(2, device="meta"), max_seqlen=8)
    with pytest.raises(ValueError, match="memory"):
        layer(x, **kw)
    with pytest.raises(ValueError, match="cu_seqlens_k"):
        layer(x, x, **kw)
    with pytest.raises(ValueError, match="requires memory"):
        rtx.MXFP8Attention(512, device="meta", rope=False)(x, max_seqlen_k=8, **kw)


@cuda
def test_both_modes_one_module(tmp_path):
    old, x, kw = _case()
    m = rtx.MXFP8Attention(512, device="cuda", autotune="cache", autotune_cache_dir=tmp_path)
    m.load_state_dict(old.state_dict())
    compiled = torch.compile(m, fullgraph=True, dynamic=False)
    dy = torch.randn_like(x)
    memory = x[:192].detach().clone().requires_grad_()
    for other in (None, memory):
        args = dict(kw)
        if other is not None:
            args.update(cu_seqlens_k=torch.tensor([0, 17, 64, 128, 192], dtype=torch.int32, device="cuda"),
                        max_seqlen_k=64, sin_k=kw["sin"][:192], cos_k=kw["cos"][:192])
        m.autotune_(x, other, **args)
        leaves = (x, *m.parameters()) + (() if other is None else (other,))
        def step(y):
            return y, *torch.autograd.grad(y, leaves, dy)
        ref = rtx.mxfp8_attention(x, m.q_proj.weight, m.k_proj.weight, m.v_proj.weight, m.out_proj.weight,
                                   head_dim=64, memory=other, qk_weight=m.qk_weight, log_gain=m.log_gain, **args)
        expected = step(ref)
        _check(step(m(x, other, **args)), expected)
        # Match the existing fullgraph tolerance for Inductor BF16 reductions.
        _check(step(compiled(x, other, **args)), expected, .02)
    assert len(m._plans) == 2
