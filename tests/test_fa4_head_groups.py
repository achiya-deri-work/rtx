"""The head-group backward work table follows live packed Q and K offsets."""

from contextlib import nullcontext
from dataclasses import replace
from itertools import accumulate

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode


_requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")


@pytest.fixture
def laptop_sm120():
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (device.major, device.minor, device.multi_processor_count) != (12, 0, 36):
        pytest.skip("the MHA128 head-group schedule targets a 36-SM SM120")


@pytest.fixture
def fp32_matmul():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.fixture
def capture_scratch_allocations(monkeypatch):
    from rtx._fa4.sm120 import compressed_scratch

    allocations = []
    try_scratch = compressed_scratch.try_scratch

    def track_scratch(shape, device):
        scratch = try_scratch(shape, device)
        if torch.cuda.is_current_stream_capturing():
            allocations.append(scratch is not None and scratch.data_ptr() % 128 == 0)
        return scratch

    monkeypatch.setattr(compressed_scratch, "try_scratch", track_scratch)
    return allocations


@pytest.fixture
def host_device_selection(monkeypatch):
    pytest.importorskip("cutlass")
    from rtx._fa4 import cute_dsl_utils

    def device_properties(index):
        return (121, 36) if index == 2 else (120, 36)

    monkeypatch.setattr(cute_dsl_utils, "_get_device_arch_and_num_sms", device_properties)
    monkeypatch.setattr(cute_dsl_utils, "get_num_sms_for_selection", lambda index, _: 24 if index == 1 else 36)


def test_head_groups_shape_and_device_guards(host_device_selection):
    from rtx._fa4.sm120.head_groups import use_packed_mha128_groups

    def select(
        *, q_total=20480, k_total=20480, q_bound=8192, k_bound=8192, batch=16,
        hkv=8, width=128, index=0, causal=False, strided_offsets=False, unaligned_query=False,
    ):
        device = torch.device("cuda", index)
        q = torch.empty((q_total, 8, width), dtype=torch.bfloat16, device=device)
        if unaligned_query:
            q = torch.empty(q.numel() + 1, dtype=q.dtype, device=device)[1:].view(q.shape)
        k = torch.empty((k_total, hkv, width), dtype=q.dtype, device=device)
        cu_q = torch.empty(batch + 1, dtype=torch.int32, device=device)
        cu_k = torch.empty(2 * batch + 1, dtype=cu_q.dtype, device=device)[::2] if strided_offsets else cu_q
        return use_packed_mha128_groups(q, k, k, cu_q, cu_k, q_bound, k_bound, causal)

    with FakeTensorMode():
        assert select()
        assert select(q_total=18432, k_total=22528, q_bound=7168, k_bound=8192)
        for options in (
            {"q_total": 18431}, {"k_total": 22529}, {"q_bound": 7167}, {"k_bound": 8193},
            {"batch": 15}, {"hkv": 2}, {"width": 64}, {"index": 1}, {"index": 2},
            {"causal": True}, {"strided_offsets": True}, {"unaligned_query": True},
        ):
            assert not select(**options), options

        four_k = dict(q_total=49152, k_total=49152, q_bound=4096, k_bound=4096)
        assert select(**four_k)
        assert select(q_total=40960, k_total=65536, q_bound=3584, k_bound=4096)
        for options in (
            {"q_total": 40959}, {"k_total": 65537}, {"q_bound": 3583}, {"k_bound": 4097},
            {"q_total": 20480}, {"q_bound": 8192}, {"batch": 15}, {"hkv": 2},
            {"width": 64}, {"index": 1}, {"index": 2}, {"causal": True},
            {"strided_offsets": True}, {"unaligned_query": True},
        ):
            assert not select(**(four_k | options)), options


@pytest.mark.parametrize(("total", "bound"), [(20480, 8192), (49152, 4096)])
def test_head_groups_backend_fallback_guards(host_device_selection, monkeypatch, total, bound):
    from rtx import _fa4_backend
    from rtx._fa4 import interface

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(_fa4_backend, "backward_packed_mha128_groups", lambda *args: "grouped")
    monkeypatch.setattr(interface, "_flash_attn_bwd", lambda *args, **kwargs: kwargs)

    with FakeTensorMode():
        q = torch.empty((total, 8, 128), dtype=torch.bfloat16, device="cuda:0")
        dout_strided = torch.empty_strided(q.shape, (2048, 128, 1), dtype=q.dtype, device=q.device)
        lse = torch.empty((8, q.shape[0]), dtype=torch.float32, device=q.device)
        cu = torch.empty(17, dtype=torch.int32, device=q.device)

        def backward(*, deterministic=False, dlse=None, dout=q):
            monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
            return _fa4_backend.backward(q, q, q, q, dout, lse, cu, cu, bound, bound, False, 0.125, dlse)

        assert backward() == "grouped"
        assert backward(deterministic=True)["deterministic"] is True
        assert backward(dlse=lse)["dlse"] is lse
        assert backward(dout=dout_strided)["dq"].is_contiguous()


def _offsets(lengths):
    return torch.tensor(tuple(accumulate(lengths, initial=0)), dtype=torch.int32, device="cuda")


def _expected_work(q_lengths, k_lengths, grid):
    # Stable order by query tiles keeps equal-cost sequences in batch order.
    batches = sorted(range(len(q_lengths)), key=lambda batch: -((q_lengths[batch] + 31) // 32))
    records = [
        batch * 512 + head * 256 + tile
        for batch in batches
        for head in range(2)
        for tile in range((k_lengths[batch] + 127) // 128)
    ]
    return records + [-1] * (grid - len(records))


@_requires_cuda
def test_head_groups_worklist_live_layout():
    from rtx._fa4.sm120.packed_grad import packed_two_head_work

    q_a = (63, 32, 64, 0, 8192, 0, 65, 32, *(0,) * 8)
    q_b = (0, 65, 31, 32, 0, 32, 8192, 64, 32, *(0,) * 7)
    k_a = (129, 257, 128, 1, 8192, 0, 255, 16, *(0,) * 8)
    k_b = (0, 0, 515, 0, 8192, 0, 0, 271, *(0,) * 8)
    assert sum(q_a) == sum(q_b) and sum(k_a) == sum(k_b)
    grid = 2 * ((sum(k_a) + 16 * 127) // 128)
    guard = -73
    caller = torch.cuda.current_stream()
    canonical = ((q_a, k_a), (q_b, k_b))
    captures = []
    for q_lengths, k_lengths in canonical:
        cu_q, cu_k = _offsets(q_lengths), _offsets(k_lengths)
        storage = torch.full((grid + 2,), guard, dtype=torch.int32, device="cuda")
        work = storage[1:-1]
        packed_two_head_work[(17,)](cu_q, cu_k, work, grid, num_warps=1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            packed_two_head_work[(17,)](cu_q, cu_k, work, grid, num_warps=1)
        captures.append((graph, torch.cuda.Stream(), cu_q, cu_k, storage))

    # The changed K distribution has fewer live panels. It must overwrite the
    # old trailing records with sentinels on replay. Run the graphs on distinct streams.
    for layouts in (canonical, canonical[::-1], canonical):
        for (graph, stream, cu_q, cu_k, _), (q_lengths, k_lengths) in zip(captures, layouts, strict=True):
            cu_q.copy_(_offsets(q_lengths))
            cu_k.copy_(_offsets(k_lengths))
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                graph.replay()
        for (_, stream, _, _, storage), (q_lengths, k_lengths) in zip(captures, layouts, strict=True):
            caller.wait_stream(stream)
            assert storage.tolist() == [guard, *_expected_work(q_lengths, k_lengths, grid), guard]


def _capture_training(inputs, dout, options, *, heads_per_group=2):
    from benchmarks.bench_rtx_fa4 import graph_kernels
    from rtx import flash_attention

    def step():
        out = flash_attention(*inputs, **options)
        return out, *torch.autograd.grad(out, inputs, dout)

    step()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        result = step()
    graph.instantiate()
    symbols = graph_kernels(graph)
    work_kernel = "packed_one_head_work" if heads_per_group == 1 else "packed_two_head_work"
    assert sum(work_kernel in name for name in symbols) == 1, symbols
    assert sum("DKDVSm120" in name for name in symbols) == 8 // heads_per_group, symbols
    return graph, result, symbols


def _check_fp32(actual, expected):
    for name, got, reference in zip(("O", "dQ", "dK", "dV"), actual, expected, strict=True):
        assert got.is_contiguous(), name
        error = got.detach().float() - reference
        assert torch.isfinite(error).all(), name
        relative_l2 = error.norm() / reference.norm()
        max_abs = error.abs().max()
        max_bound = 0.04 * reference.abs().max() + 2e-5
        assert relative_l2 <= 0.012, (name, relative_l2.item())
        assert max_abs <= max_bound, (name, max_abs.item(), max_bound.item())


def _check_empty_segments(actual, case):
    q_ends = tuple(accumulate(case.q_lengths, initial=0))
    k_ends = tuple(accumulate(case.k_lengths, initial=0))
    for batch, (q_len, k_len) in enumerate(zip(case.q_lengths, case.k_lengths, strict=True)):
        if q_len and not k_len:
            for value in actual[:2]:
                assert value[q_ends[batch]:q_ends[batch + 1]].count_nonzero().item() == 0
        if k_len and not q_len:
            for value in actual[2:]:
                assert value[k_ends[batch]:k_ends[batch + 1]].count_nonzero().item() == 0


def _check_training(actual, expected, case):
    _check_fp32(actual, expected)
    _check_empty_segments(actual, case)


def _training_batch(case, tensors, batch):
    lengths = (case.q_lengths, case.q_lengths, case.k_lengths, case.k_lengths)
    return tuple(t.split(lens)[batch] for t, lens in zip(tensors, lengths, strict=True))


def _reference_probe(case, inputs, dout, batch):
    from benchmarks.qualify_fa4_numerics import reference

    q, k, v = inputs
    qs, gos, ks, vs = _training_batch(case, (q, dout, k, v), batch)
    probe = replace(case, q_lengths=(len(qs),), k_lengths=(len(ks),))
    return reference(probe, (qs, ks, vs), gos, None, chunk_size=128)


def _check_training_probes(actual, expected, case):
    for name, tensor in zip(("O", "dQ", "dK", "dV"), actual, strict=True):
        assert tensor.is_contiguous(), name
        assert torch.isfinite(tensor).all(), name
    _check_empty_segments(actual, case)
    for batch, reference in expected.items():
        _check_fp32(_training_batch(case, actual, batch), reference)


@_requires_cuda
def test_one_head_groups_public_replay_with_rectangular_offsets(
    laptop_sm120, fp32_matmul, capture_scratch_allocations,
):
    from benchmarks.bench_rtx_fa4 import CASES, input_data

    base = CASES["b16_4k_bidi_mha128"]
    q_changed = replace(base, q_lengths=(0, 4095, 3200, 3969, 3329, *base.q_lengths[5:]))
    qk_changed = replace(q_changed, k_lengths=(
        3072, 4093, 0, 3969, 3329, 3839, 3456, 3842,
        3583, 129, 3712, 3456, 3201, 3327, 2944, 3200,
    ))
    assert sum(q_changed.q_lengths) == sum(base.q_lengths) == sum(qk_changed.k_lengths)
    inputs, dout, options = input_data(base, seed=1471)
    options["cu_seqlens_k"] = options["cu_seqlens_k"].clone()
    graph, actual, symbols = _capture_training(inputs, dout, options, heads_per_group=1)
    assert len(capture_scratch_allocations) == 8
    assert sum("_prepare_compressed_heads" in name for name in symbols) == sum(capture_scratch_allocations), symbols

    # Probe all eight heads of complete sequences. This retains every Q and K
    # contribution to dK and dV while keeping the FP32 oracle small.
    base_reference = {1: _reference_probe(base, inputs, dout, 1)}
    for case, probes in ((base, (1,)), (q_changed, (1,)), (qk_changed, (1, 9)), (base, (1,))):
        options["cu_seqlens_q"].copy_(_offsets(case.q_lengths))
        options["cu_seqlens_k"].copy_(_offsets(case.k_lengths))
        for tensor in actual:
            tensor.detach().fill_(float("nan"))
        graph.replay()
        expected = base_reference if case is base else {
            batch: _reference_probe(case, inputs, dout, batch) for batch in probes
        }
        _check_training_probes(actual, expected, case)


@_requires_cuda
def test_head_groups_public_replay_with_rectangular_offsets(
    laptop_sm120, fp32_matmul, capture_scratch_allocations,
):
    from benchmarks.bench_rtx_fa4 import CASES, input_data
    from benchmarks.qualify_fa4_numerics import reference

    base = CASES["b16_8k_bidi_mha128"]
    q_changed = replace(base, q_lengths=(8191, 577, 3584, 0, 2048, 96, 1535, 129, *base.q_lengths[8:]))
    qk_changed = replace(q_changed, k_lengths=(8191, 0, 3969, 192, 2048, 96, 1537, 127, *base.k_lengths[8:]))
    assert sum(q_changed.q_lengths) == sum(base.q_lengths) == sum(qk_changed.k_lengths)
    inputs, dout, options = input_data(base, seed=773)
    options["cu_seqlens_k"] = options["cu_seqlens_k"].clone()
    graph, actual, symbols = _capture_training(inputs, dout, options)
    assert len(capture_scratch_allocations) == 4
    assert sum("_prepare_compressed_heads" in name for name in symbols) == sum(capture_scratch_allocations), symbols

    base_reference = reference(base, inputs, dout, None, chunk_size=128)
    for case in (base, q_changed, qk_changed, base):
        options["cu_seqlens_q"].copy_(_offsets(case.q_lengths))
        options["cu_seqlens_k"].copy_(_offsets(case.k_lengths))
        for tensor in actual:
            tensor.detach().fill_(float("nan"))
        graph.replay()
        expected = base_reference if case is base else reference(case, inputs, dout, None, chunk_size=128)
        _check_training(actual, expected, case)


@pytest.fixture
def unavailable_compressed_scratch(monkeypatch):
    from rtx._fa4.sm120 import compressed_scratch

    allocations = []

    def unavailable(shape, device):
        allocations.append((shape, device))
        return None

    monkeypatch.setattr(compressed_scratch, "try_scratch", unavailable)
    return allocations


@_requires_cuda
def test_head_groups_compressed_allocator_fallback(laptop_sm120, fp32_matmul, unavailable_compressed_scratch):
    from benchmarks.bench_rtx_fa4 import Case, input_data
    from benchmarks.qualify_fa4_numerics import reference

    # Valid 8K upper bounds with mostly shorter sequences keep this reference small.
    case = Case(True, (0, 1537, 2303, *(1280,) * 13), (257, 0, 3583, *(1280,) * 13), 8, 8, 128, False)
    inputs, dout, options = input_data(case, seed=117)
    options.update(max_seqlen_q=8192, max_seqlen_k=8192)
    graph, actual, symbols = _capture_training(inputs, dout, options)
    assert len(unavailable_compressed_scratch) == 8  # Four warmup and four capture requests.
    assert all("_prepare_compressed_heads" not in name for name in symbols), symbols

    for tensor in actual:
        tensor.detach().fill_(float("nan"))
    graph.replay()
    _check_training(actual, reference(case, inputs, dout, None, chunk_size=128), case)


@_requires_cuda
def test_one_head_groups_compressed_allocator_fallback(laptop_sm120, fp32_matmul, unavailable_compressed_scratch):
    from benchmarks.bench_rtx_fa4 import Case, input_data

    case = Case(True, (0, 2560, 129, 3327, *(2912,) * 12), (257, 0, 257, 3582, *(3072,) * 12), 8, 8, 128, False)
    inputs, dout, options = input_data(case, seed=1831)
    options.update(max_seqlen_q=4096, max_seqlen_k=4096)
    graph, actual, symbols = _capture_training(inputs, dout, options, heads_per_group=1)
    assert len(unavailable_compressed_scratch) == 16  # Eight warmup and eight capture requests.
    assert all("_prepare_compressed_heads" not in name for name in symbols), symbols

    for tensor in actual:
        tensor.detach().fill_(float("nan"))
    graph.replay()
    _check_training_probes(actual, {2: _reference_probe(case, inputs, dout, 2)}, case)
