"""Selection and compile-cache isolation for the 4K packed causal MHA64 backward."""
import pytest
import torch


def test_static_registers_require_long_causal_mha64_on_36_sms(monkeypatch):
    pytest.importorskip("cutlass")
    from rtx._fa4 import interface
    from rtx._fa4.sm120 import bwd_runtime as bwd

    class CacheLookup(Exception):
        pass

    class CaptureKey(dict):
        def __contains__(self, key):
            raise CacheLookup(key)

    # Run the production planner up to the first main-kernel cache lookup.
    # Meta tensors carry the packed layout and allocate no gradient storage.
    monkeypatch.setattr(interface, "_bwd_preprocess", lambda *args, **kwargs: None)
    monkeypatch.setattr(bwd, "_l2_group_bytes", lambda _: 16 << 20)

    def select(*, bound=4096, total=49152, kv_heads=8, causal=True, sms=36):
        monkeypatch.setattr(bwd, "_num_sms", lambda _: sms)
        q = torch.empty((total, 8, 64), dtype=torch.bfloat16, device="meta")
        k = q.new_empty((total, kv_heads, 64))
        lse = q.new_empty((8, total), dtype=torch.float32)
        cu = q.new_empty((17,), dtype=torch.int32)
        with pytest.raises(CacheLookup) as lookup:
            bwd.flash_attn_bwd(
                q, k, k, q, q, lse, softmax_scale=0.125, causal=causal, local=False,
                window_size_left=None, window_size_right=None, cu_seqlens_q=cu, cu_seqlens_k=cu,
                seqused_q=None, seqused_k=None, max_seqlen_q=bound, max_seqlen_k=bound,
                deterministic=False, dq=q, dk=k, dv=k, dlse=None, learnable_sink=None,
                fake_mode=True, compile_cache=CaptureKey(),
            )
        return dict(zip(bwd.DKDV_KEY_FIELDS, lookup.value.args[0], strict=True))

    chosen = select()
    assert chosen["kernel"] == "sm120_dkdv" and chosen["static_registers"] is True
    assert chosen["tma_ws"] and not chosen["skip_masked_warps"]
    assert select(bound=8192, total=20480) == chosen
    assert select(bound=8192, total=20480, causal=False)["static_registers"] is False
    assert select(bound=8192, total=20480, kv_heads=2)["static_registers"] is False
    assert select(bound=8192, total=49152)["static_registers"] is False
    assert select(kv_heads=2)["static_registers"] is False
    assert select(bound=2048, total=20480)["static_registers"] is False
    assert select(causal=False)["static_registers"] is False
    # Identical input and tile layouts require separate compiled register policies.
    assert select(sms=24) == {**chosen, "static_registers": False}
