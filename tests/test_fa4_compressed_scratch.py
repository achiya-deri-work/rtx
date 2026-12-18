"""Compressed dQ scratch dispatch and packed offset replay."""

import sys
from dataclasses import replace
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("kv_heads", (8, 2), ids=("mha", "gqa"))
def test_compressed_d64_dispatch_and_prepostprocess_cache(monkeypatch, kv_heads):
    pytest.importorskip("cutlass")
    from rtx._fa4 import interface
    from rtx._fa4.bwd_accum_tile import AccumTileOrder
    from rtx._fa4.sm120 import bwd_runtime as bwd
    from rtx._fa4.sm120 import packed_grad

    def no_launch(*args, **kwargs):
        pass

    class CompiledMain:
        def __contains__(self, key):
            return True

        def __getitem__(self, key):
            return no_launch

    requests = []
    preprocess_launches = []
    grouped_launches = []
    postprocess_launches = []
    preprocess_keys = {}
    postprocess_keys = {}

    def try_scratch(shape, device):
        requests.append(shape)
        if allocation == "unavailable":
            return None
        base = torch.empty(shape[0] + 32, dtype=torch.float32, device=device)
        start = (-base.data_ptr() % 128) // 4
        if allocation == "misaligned":
            start += 1
        return base[start:start + shape[0]]

    def compile_preprocess(*key):
        def launch(out, dout, dpsum, lse, lse_log2, dq_accum, *args):
            preprocess_launches.append((key, (dpsum, lse_log2, dq_accum)))

        return launch

    def prepare_grouped(out, dout, lse, dpsum, lse_log2, dq_accum, cu_q, tile):
        grouped_launches.append(((out, dout, lse, cu_q), tile, (dpsum, lse_log2, dq_accum)))

    def compile_postprocess(*key):
        def launch(accum, *args):
            postprocess_launches.append((key, accum))

        return launch

    monkeypatch.setitem(
        sys.modules, "rtx._fa4.sm120.compressed_scratch",
        SimpleNamespace(try_scratch=try_scratch),
    )
    monkeypatch.setattr(interface, "_compile_bwd_preprocess", compile_preprocess)
    monkeypatch.setattr(interface._bwd_preprocess, "compile_cache", preprocess_keys)
    monkeypatch.setattr(interface, "_compile_bwd_postprocess", compile_postprocess)
    monkeypatch.setattr(interface._bwd_postprocess_convert, "compile_cache", postprocess_keys)
    monkeypatch.setattr(packed_grad, "prepare_compressed_heads", prepare_grouped)
    monkeypatch.setattr(bwd, "_l2_group_bytes", lambda _: 16 << 20)
    monkeypatch.setattr(bwd, "_num_sms", lambda _: 36)
    monkeypatch.setattr(bwd, "_deterministic_head_split", lambda *args: 1)

    def select(
        *, q_bound=8192, k_bound=8192, q_total=20480, k_total=20480,
        batch=16, width=64, k_heads=kv_heads, alignment="aligned", target_device=True,
        scratch="aligned", fake_mode=False, dlse=False, dtype=torch.bfloat16, **options,
    ):
        nonlocal allocation
        allocation = scratch
        monkeypatch.setattr(bwd, "_stream_q_prep_device", lambda _: target_device)
        q = torch.empty((q_total, 8, width), dtype=dtype)
        k = q.new_empty((k_total, k_heads, width))
        lse = q.new_empty((8, q_total), dtype=torch.float32)
        cu_q = q.new_empty((batch + 1,), dtype=torch.int32)
        cu_k = cu_q
        dout = q
        if alignment == "misaligned":
            dout = q.new_empty(q.numel() + 1)[1:].view_as(q)
        elif alignment == "strided":
            dout = q.new_empty((8, q_total, width)).transpose(0, 1)
        elif alignment == "strided_offsets":
            cu_k = q.new_empty((2 * batch + 2,), dtype=torch.int32)[::2]

        settings = dict(
            softmax_scale=width ** -0.5, causal=False, local=False,
            window_size_left=None, window_size_right=None, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            seqused_q=None, seqused_k=None, max_seqlen_q=q_bound, max_seqlen_k=k_bound,
            deterministic=False, dq=q, dk=k, dv=k, dlse=lse if dlse else None,
            learnable_sink=None, fake_mode=fake_mode, compile_cache=CompiledMain(),
        )
        bwd.flash_attn_bwd(q, k, k, q, dout, lse, **(settings | options))
        return q, dout, lse, cu_q

    dtype = interface.torch2cute_dtype_map[torch.bfloat16]
    ordinary_pre_key = (
        dtype, 64, 64, 64, True, False, False, True, False, True,
        True, False, interface.PackGQA.OFF, 1, 1, False, 32, False,
    )
    ordinary_post_key = (
        dtype, 64, 64, 256, 4, False, True, False, False, 1, 120, False, None,
        32, AccumTileOrder.ROW_MAJOR, 1,
    )
    allocation = None
    for count, scratch in enumerate(("unavailable", "misaligned"), start=1):
        select(scratch=scratch)
        assert len(requests) == count
        assert set(preprocess_keys) == {ordinary_pre_key}
        assert set(postprocess_keys) == {ordinary_post_key}
        assert not grouped_launches
        assert len(preprocess_launches) == len(postprocess_launches) == 1
        pre_key, fallback_views = preprocess_launches.pop()
        post_key, accum = postprocess_launches.pop()
        assert pre_key == ordinary_pre_key
        assert post_key == ordinary_post_key and accum is fallback_views[-1]
        assert len({view.untyped_storage().data_ptr() for view in fallback_views}) == 3

    inputs = select()
    assert len(requests) == 3
    compact_post_key = (*ordinary_post_key, True)
    assert set(preprocess_keys) == {ordinary_pre_key}
    assert set(postprocess_keys) == {ordinary_post_key, compact_post_key}

    def take_preprocess(expected_inputs):
        if kv_heads == 2:
            assert not preprocess_launches
            (grouped_inputs, tile, views), = grouped_launches
            grouped_launches.clear()
            assert tile == 64
            assert all(got is want for got, want in zip(grouped_inputs, expected_inputs, strict=True))
        else:
            assert not grouped_launches
            (pre_key, views), = preprocess_launches
            preprocess_launches.clear()
            assert pre_key == ordinary_pre_key
        return views

    compact_views = take_preprocess(inputs)
    (post_key, accum), = postprocess_launches
    postprocess_launches.clear()
    assert post_key == compact_post_key and accum is compact_views[-1]
    assert [t.shape for t in compact_views] == [t.shape for t in fallback_views]
    assert [t.stride() for t in compact_views] == [t.stride() for t in fallback_views]
    dpsum, lse_log2, dq_accum = compact_views
    assert all(t.untyped_storage().data_ptr() == dq_accum.untyped_storage().data_ptr()
               for t in compact_views)
    assert dq_accum.data_ptr() % 128 == 0
    assert dpsum.data_ptr() - dq_accum.data_ptr() == dq_accum.numel() * dq_accum.element_size()
    assert lse_log2.data_ptr() - dpsum.data_ptr() == dpsum.numel() * dpsum.element_size()
    assert requests[-1] == (sum(t.numel() for t in compact_views),)

    for count, options in enumerate((
        {"q_bound": 6144, "k_bound": 8192, "q_total": 16384, "k_total": 24576},
        {"q_bound": 8192, "k_bound": 6144, "q_total": 24576, "k_total": 16384},
    ), start=4):
        inputs = select(**options)
        assert len(requests) == count
        views = take_preprocess(inputs)
        (post_key, accum), = postprocess_launches
        postprocess_launches.clear()
        assert post_key == compact_post_key and accum is views[-1]
    for options in (
        {"q_bound": 6143}, {"q_bound": 8193}, {"k_bound": 6143}, {"k_bound": 8193},
        {"q_total": 16383}, {"q_total": 24577}, {"k_total": 16383}, {"k_total": 24577},
        {"batch": 15}, {"batch": 17}, {"width": 56}, {"k_heads": 4}, {"k_heads": 1},
        {"dtype": torch.float16}, {"target_device": False},
        {"alignment": "misaligned"}, {"alignment": "strided"}, {"alignment": "strided_offsets"},
        {"causal": True}, {"deterministic": True}, {"dlse": True}, {"fake_mode": True},
        {"window_size_left": 8192}, {"aux_tensors": []}, {"aux_scalars": []},
    ):
        select(**options)
        assert len(requests) == 5, options
        assert not grouped_launches, options
        preprocess_launches.clear()
        postprocess_launches.clear()


def test_compressed_d64_postprocess_constructor_guard():
    cutlass = pytest.importorskip("cutlass")
    from rtx._fa4.bwd_accum_tile import AccumTileOrder
    from rtx._fa4.flash_bwd_postprocess import FlashAttentionBackwardPostprocess

    settings = dict(
        dtype=cutlass.BFloat16, head_dim=64, arch=120, tile_m=64, AtomLayoutMdQ=4,
        accum_order=AccumTileOrder.ROW_MAJOR, discard_dq_accum=True,
    )
    assert FlashAttentionBackwardPostprocess(**settings).discard_dq_accum
    assert FlashAttentionBackwardPostprocess(
        **(settings | {"head_dim": 128, "tile_m": 32, "AtomLayoutMdQ": 2})
    ).discard_dq_accum
    for overrides in (
        {"arch": 121}, {"dtype": cutlass.Float16}, {"head_dim": 56}, {"tile_m": 32},
        {"num_threads": 128}, {"AtomLayoutMdQ": 1}, {"dQ_swapAB": True},
        {"cluster_size": 2}, {"pack_factor": 2}, {"accum_order": None},
    ):
        with pytest.raises(AssertionError, match="dQ discard"):
            FlashAttentionBackwardPostprocess(**(settings | overrides))
    assert not FlashAttentionBackwardPostprocess(cutlass.BFloat16, 64, 120).discard_dq_accum


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
@pytest.mark.parametrize(
    "case_name, compressed",
    (
        pytest.param("b16_8k_bidi_mha64", True, id="mha"),
        pytest.param("b16_8k_bidi_gqa64", True, id="gqa"),
        pytest.param("b16_2k_causal_gqa64", True, id="causal-gqa-compressed"),
        pytest.param("b16_2k_causal_gqa64", False, id="causal-gqa-fallback"),
        pytest.param("b16_4k_causal_gqa128", True, id="4k-causal-gqa128-compressed"),
        pytest.param("b16_4k_causal_gqa128", False, id="4k-causal-gqa128-fallback"),
    ),
)
def test_compressed_scratch_replay_with_rectangular_offsets(monkeypatch, case_name, compressed):
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (device.major, device.minor, device.multi_processor_count) != (12, 0, 36):
        pytest.skip("compressed dQ scratch targets a 36-SM SM120")

    from benchmarks.bench_rtx_fa4 import CASES, graph_kernels, input_data
    from benchmarks.qualify_fa4_numerics import reference
    from rtx import flash_attention
    from rtx._fa4 import interface
    from rtx._fa4.sm120 import bwd_runtime, compressed_scratch

    try_scratch = compressed_scratch.try_scratch
    if compressed:
        target = torch.device("cuda", torch.cuda.current_device())
        probe = try_scratch((1024,), target)
        if probe is None:
            pytest.skip("compressed allocation unavailable")
        assert probe.device == target and probe.dtype == torch.float32 and probe.data_ptr() % 128 == 0
        del probe

    canonical = CASES[case_name]
    split_kv = case_name == "b16_4k_causal_gqa128"
    # Keep the packed totals fixed while moving Q and K boundaries independently.
    if split_kv:
        ragged = replace(
            canonical,
            q_lengths=(4096, 0, 4096, 4096, *canonical.q_lengths[4:]),
            k_lengths=(0, 4096, 1025, 128, 129, *((4096,) * 9), 3966, 2944),
        )
    elif canonical.causal:
        # Include empty Q and K, a masked Q prefix, and 128/129-key sequences.
        ragged = replace(
            canonical,
            q_lengths=(1536, 0, 1536, 2048, 768, 1792, *canonical.q_lengths[6:]),
            k_lengths=(0, 2048, 513, 2048, 128, 129, 2048, 2048, 2048, 1773, 1105, *canonical.k_lengths[11:]),
        )
    else:
        ragged = replace(
            canonical,
            q_lengths=(8191, 577, 3584, 0, 2048, 96, 1535, 129, *canonical.q_lengths[8:]),
            k_lengths=(8191, 0, 3969, 192, 2048, 96, 1537, 127, *canonical.k_lengths[8:]),
        )
    assert sum(ragged.q_lengths) == sum(canonical.q_lengths)
    assert sum(ragged.k_lengths) == sum(canonical.k_lengths)
    inputs, dout, options = input_data(canonical, seed=773)
    options["cu_seqlens_k"] = options["cu_seqlens_k"].clone()

    def training_step():
        out = flash_attention(*inputs, **options)
        return out, *torch.autograd.grad(out, inputs, dout)

    acquired = []
    discarded = []
    head_splits = []
    convert = interface._bwd_postprocess_convert
    head_split = bwd_runtime._head_split

    def record_scratch(shape, device):
        slab = try_scratch(shape, device) if compressed else None
        acquired.append(slab is not None and slab.data_ptr() % 128 == 0)
        return slab

    def record_conversion(*args, **kwargs):
        discarded.append(kwargs.get("discard_dq_accum", False))
        return convert(*args, **kwargs)

    def record_head_split(*args, **kwargs):
        split = head_split(*args, **kwargs)
        head_splits.append(split)
        return split

    monkeypatch.setattr(compressed_scratch, "try_scratch", record_scratch)
    record_conversion.compile_cache = convert.compile_cache
    monkeypatch.setattr(interface, "_bwd_postprocess_convert", record_conversion)
    if split_kv:
        monkeypatch.setattr(bwd_runtime, "_head_split", record_head_split)

    expect_discard = compressed and not canonical.causal
    conversions = [False, False, expect_discard] if split_kv else [expect_discard]
    expected_head_splits = [2] if split_kv else []
    training_step()
    assert acquired == [compressed]
    assert discarded == conversions
    assert head_splits == expected_head_splits
    acquired.clear()
    discarded.clear()
    head_splits.clear()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        actual = training_step()
    graph.instantiate()
    symbols = graph_kernels(graph)
    expect_grouped = compressed and canonical.hkv == 2
    assert sum("BackwardPreprocess" in name for name in symbols) == (not expect_grouped)
    assert sum("prepare_compressed_heads" in name for name in symbols) == expect_grouped
    assert sum("BackwardPostprocess" in name for name in symbols) == len(conversions)
    assert acquired == [compressed]
    assert discarded == conversions
    assert head_splits == expected_head_splits

    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        expected_canonical = reference(canonical, inputs, dout, None, chunk_size=128)
        for replay, case in enumerate((canonical, ragged, canonical)):
            q_offsets = tuple(accumulate(case.q_lengths, initial=0))
            k_offsets = tuple(accumulate(case.k_lengths, initial=0))
            for arg, offsets in (("cu_seqlens_q", q_offsets), ("cu_seqlens_k", k_offsets)):
                tensor = options[arg]
                tensor.copy_(tensor.new_tensor(offsets))
            for tensor in actual:
                tensor.detach().fill_(float("nan"))
            graph.replay()

            expected = (expected_canonical if case is canonical
                        else reference(case, inputs, dout, None, chunk_size=128))
            for name, got, want, lengths, offsets in zip(
                ("O", "dQ", "dK", "dV"), actual, expected,
                (case.q_lengths, case.q_lengths, case.k_lengths, case.k_lengths),
                (q_offsets, q_offsets, k_offsets, k_offsets), strict=True,
            ):
                got = got.detach().float()
                assert torch.isfinite(got).all(), (replay, name)
                error = got - want
                assert error.norm() <= 0.012 * want.norm(), (replay, name)
                assert error.abs().max() <= 0.04 * want.abs().max() + 2e-5, (replay, name)
                if case is ragged:
                    tails = [end - 1 for n, end in zip(lengths, offsets[1:], strict=True) if n % 128]
                    assert torch.all(error[tails].norm(dim=-1) <= 0.04 * want[tails].norm(dim=-1) + 2e-5), name

            if case is ragged:
                for batch, (nq, nk) in enumerate(zip(case.q_lengths, case.k_lengths, strict=True)):
                    if nq == 0 and nk > 0:
                        for tensor in actual[2:]:
                            assert tensor[k_offsets[batch]:k_offsets[batch + 1]].count_nonzero().item() == 0
                    masked = nq if nk == 0 else (max(0, nq - nk) if case.causal else 0)
                    if masked:
                        first = q_offsets[batch]
                        for tensor in actual[:2]:
                            assert tensor[first:first + masked].count_nonzero().item() == 0
    finally:
        torch.set_float32_matmul_precision(old_precision)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
def test_compressed_scratch_graphs_have_independent_lifetimes():
    from cuda.bindings import driver
    from rtx._fa4.sm120.compressed_scratch import clear_eager_pools, try_scratch

    device = torch.empty(1, device="cuda").device
    shape = (1 << 19,)
    probe = try_scratch(shape, device)
    if probe is None:
        pytest.skip("driver or allocator does not support compressed allocations")
    del probe

    def compression(address):
        status, handle = driver.cuMemRetainAllocationHandle(address)
        if status in (driver.CUresult.CUDA_ERROR_INVALID_VALUE, driver.CUresult.CUDA_ERROR_NOT_FOUND):
            return None
        assert status == driver.CUresult.CUDA_SUCCESS
        try:
            status, prop = driver.cuMemGetAllocationPropertiesFromHandle(handle)
            assert status == driver.CUresult.CUDA_SUCCESS
            return int(prop.allocFlags.compressionType)
        finally:
            assert driver.cuMemRelease(handle)[0] == driver.CUresult.CUDA_SUCCESS

    capture_stream = torch.cuda.Stream(device=device)

    def capture(value):
        output = torch.empty(shape, device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            temp = try_scratch(shape, device)
            assert temp is not None
            address = temp.data_ptr()
            temp.fill_(value)
            output.copy_(temp)
        assert compression(address) == int(driver.CUmemAllocationCompType.CU_MEM_ALLOCATION_COMP_GENERIC)
        return graph, output, address

    first, out_a, a = capture(11)
    second, out_b, b = capture(17)
    assert a != b
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    for _ in range(4):
        with torch.cuda.stream(streams[0]):
            first.replay()
        with torch.cuda.stream(streams[1]):
            second.replay()
    first.reset()
    torch.cuda.empty_cache()
    assert compression(a) is None
    assert compression(b) == int(driver.CUmemAllocationCompType.CU_MEM_ALLOCATION_COMP_GENERIC)
    second.replay()
    torch.cuda.synchronize(device)
    assert (out_a == 11).all() and (out_b == 17).all()
    second.reset()
    clear_eager_pools()
    torch.cuda.empty_cache()
    assert compression(b) is None
