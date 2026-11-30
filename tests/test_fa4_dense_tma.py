"""Dense causal GQA backward geometry and bottom-right mask regressions."""
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode


def test_dense_tma_geometry_and_device(monkeypatch):
    from rtx._fa4 import interface
    from rtx._fa4.sm120 import bwd_runtime as runtime

    class Selected(Exception):
        pass

    class Inspect:
        def __contains__(self, key):
            raise Selected(dict(zip(runtime.DKDV_KEY_FIELDS, key, strict=True)))

    def probe(nq, nk, *, index=0, causal=True, dlse=False, strided=False):
        with FakeTensorMode():
            device = torch.device("cuda", index)
            q = torch.empty((1, nq * (2 if strided else 1), 8, 128), device=device, dtype=torch.bfloat16)
            if strided:
                q = q[:, ::2]
            k = torch.empty((1, nk, 2, 128), device=device, dtype=q.dtype)
            lse = torch.empty((1, 8, nq), device=device, dtype=torch.float32)
            with pytest.raises(Selected) as captured:
                runtime.flash_attn_bwd(
                    q, k, k, q, q, lse, softmax_scale=0.125, causal=causal, local=False,
                    window_size_left=None, window_size_right=None, cu_seqlens_q=None, cu_seqlens_k=None,
                    seqused_q=None, seqused_k=None, max_seqlen_q=nq, max_seqlen_k=nk,
                    deterministic=False, dq=torch.empty_like(q), dk=torch.empty_like(k), dv=torch.empty_like(k),
                    dlse=lse if dlse else None, learnable_sink=None, fake_mode=True, compile_cache=Inspect(),
                )
        key = captured.value.args[0]
        return key['tile_m'], key['tile_n'], key['warps'], key['head_split'], key['tma_ws']

    target = SimpleNamespace(major=12, minor=0, multi_processor_count=36, shared_memory_per_multiprocessor=102400)
    smaller = SimpleNamespace(**{**vars(target), "shared_memory_per_multiprocessor": 98304})
    runtime._compact_dense_tma_device.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda index: (target, smaller)[index])
        monkeypatch.setattr(runtime, '_num_sms', lambda index: 36)
        monkeypatch.setattr(runtime, '_l2_bytes', lambda index: 32 << 20)
        monkeypatch.setattr(runtime, '_l2_group_bytes', lambda index: 16 << 20)
        monkeypatch.setattr(interface, '_bwd_preprocess', lambda *args, **kwargs: None)
        # FakeTensorMode can represent CUDA shapes on a CPU build; only this
        # device selector needs simulated CUDA availability.
        with monkeypatch.context() as scoped:
            scoped.setattr(torch.cuda, 'is_available', lambda: True)
            assert runtime._compact_dense_tma_device(0)
            assert not runtime._compact_dense_tma_device(1)
        compact = (16, 64, 4, 4, True)
        for nq, nk in ((1536,1536), (1473,1457), (1569,1599), (1409,1409), (1600,1600), (1472,1536)):
            assert probe(nq, nk) == compact
        for nq, nk in ((1408,1408), (1601,1601), (1471,1536)):
            assert probe(nq, nk) != compact
        for opts in (dict(index=1), dict(causal=False), dict(dlse=True), dict(strided=True)):
            assert probe(1536, 1536, **opts) != compact
        monkeypatch.setattr(runtime, '_num_sms', lambda index: 24)
        assert probe(1536, 1536) != compact
    finally:
        runtime._compact_dense_tma_device.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("nq,nk", [(1473,1457), (1569,1599)])
def test_dense_tma_rectangular_gradients(nq, nk):
    from benchmarks.bench_rtx_fa4 import Case, input_data
    from benchmarks.qualify_fa4_numerics import reference
    import rtx
    from rtx._fa4.sm120.bwd_runtime import _compact_dense_tma_device, _num_sms

    index = torch.cuda.current_device()
    if not _compact_dense_tma_device(index) or _num_sms(index) != 36:
        pytest.skip("requires the 36-SM SM120 dense TMA profile")
    case = Case(False, (nq,), (nk,), 8, 2, 128, True)
    xs, dout, kw = input_data(case, 4910)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        o = rtx.flash_attention(*xs, **kw)
        got = (o, *torch.autograd.grad(o, xs, dout))
        expected = reference(case, xs, dout, None, 128)
        for a, e in zip(got, expected, strict=True):
            assert torch.isfinite(a).all()
            assert (a.float()-e).norm() <= 0.012 * e.norm()
        if nq > nk:
            assert o[:, :nq-nk].count_nonzero().item() == 0
            assert got[1][:, :nq-nk].count_nonzero().item() == 0
    finally:
        torch.set_float32_matmul_precision(precision)
