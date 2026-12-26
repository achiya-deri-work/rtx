"""Direct quota workspaces, including source and target overflow."""

import pytest
import torch

from rtx import _routing_hard as hard
from rtx._routing_reference import _quota_accept


def proposals(kind, e=32):
    n, k = 256 * e, 4
    rng = torch.Generator(device="cuda").manual_seed(729)
    scores = torch.rand((n, e), generator=rng, device="cuda")
    order = scores.argsort(dim=1)
    # Valid distinct sources and destinations within every token. Four
    # simultaneous hot bins exceed even a 4096-key reserved segment.
    if kind in ("hot", "ties"):
        order[:] = torch.arange(e, device="cuda")
    if kind == "balanced":
        order = (
            torch.arange(n, device="cuda")[:, None] + torch.arange(e, device="cuda")
        ) % e
    slots = torch.rand((n, k), generator=rng, device="cuda").argsort(dim=1)
    src = order[:, :k].gather(1, slots).flatten()
    dst = order[:, k : 2 * k].contiguous().flatten()
    gain = torch.randn(n * k, generator=rng, device="cuda")
    if kind == "ties":
        gain.zero_()
        gain[::2] = -0.0
    if kind == "random":
        gain[::7] = -torch.inf
    loads = torch.bincount(src, minlength=e)
    capacity = n * k // e
    return (
        src,
        dst,
        gain,
        (loads - capacity).clamp_min(0),
        (capacity - loads).clamp_min(0),
        slots,
        loads,
        torch.tensor(7, device="cuda"),
    )


def reference(args):
    src, dst, gain, surplus, deficit, slots, loads, phase = args
    keep = _quota_accept(src, gain, surplus)
    moved = keep & _quota_accept(dst, gain.masked_fill(~keep, -torch.inf), deficit)
    values = torch.where(moved, dst, src).view_as(slots)
    current = torch.empty_like(slots).scatter_(1, slots, values)
    return (
        current,
        torch.bincount(current.flatten(), minlength=loads.numel()),
        phase + 1,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 CUDA required")
@pytest.mark.parametrize("experts", (32, 128))
@pytest.mark.parametrize(
    ("stride", "combine", "items"),
    ((2048, False, 4), (4096, False, 4), (2048, True, 4), (2048, True, 8)),
)
def test_e32_direct_bins_replay(monkeypatch, experts, stride, combine, items):
    from rtx.runtime import load_kernel_symbol

    compile_bins = load_kernel_symbol(
        "routing_quota_cached", "compile_quota_direct_bins"
    )
    stages = compile_bins(1024 * experts, experts, 4, stride, combine, items)
    assert len(stages) == 5
    monkeypatch.setattr(hard, "_quota_stride", lambda *args: stride)
    monkeypatch.setattr(hard, "prepare_quota", lambda *args: stages)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        buffers = proposals("random", experts)

        def run():
            return hard.quota_apply(*buffers, True, 4, 256, True)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = run()
        for kind in ("balanced", "random", "hot", "ties", "balanced", "hot"):
            args = proposals(kind, experts)
            for buf, value in zip(buffers, args, strict=True):
                buf.copy_(value)
            graph.replay()
            for got, want in zip(result, reference(args), strict=True):
                assert torch.equal(got, want), kind
    torch.cuda.current_stream().wait_stream(stream)


def test_direct_e32_quota_compiles_only_for_selected_geometry():
    from rtx.autotune._compile_jobs import Job, hard_routing
    from rtx.routing import RoutingKernelConfig

    cfg = RoutingKernelConfig(
        qb_backend="native_warp_fused",
        segmented_quotas=True,
        quota_threads=256,
        quota_cache_items=4,
        quota_early_exit=True,
    )
    tasks = list(hard_routing({"m": 8192, "n": 32, "k": 4, "repair_rounds": 32}, cfg))
    assert tasks[0] == Job(
        "routing_quota_cached", "compile_quota_direct_bins", (32768, 32, 4, 2048)
    )
    assert hard._quota_stride(32768, 32, 4, True, 4, 256, True) == 2048
    for shape in (
        (32768, 32, 4, True, 4, 256, False),
        (32768, 32, 4, True, 8, 128, True),
        (32768, 32, 4, False, 4, 256, True),
        (32768, 32, 2, True, 4, 256, True),
        (32768, 64, 4, True, 4, 256, True),
        (16384, 32, 4, True, 4, 256, True),
    ):
        assert hard._quota_stride(*shape) == 0
