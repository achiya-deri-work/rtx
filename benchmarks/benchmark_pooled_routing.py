"""Router training replay. The fixed reference ignores changes in the supplied offsets."""

import json
import statistics

import torch

from rtx._routing_sequence import pooled_route
from rtx.routing import BalancedRouter, RoutingKernelConfig


def measure(t, b, e, d):
    k = 4
    torch.manual_seed(87)
    x = torch.randn(t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r = BalancedRouter(
        d,
        e,
        routing_scope="sequence_sinkhorn_pooled",
        top_k=k,
        device="cuda",
        backend="cute",
        autotune="off",
        affinity_precision="bf16_fp32",
        affinity_layout="row_broadcast",
        config=RoutingKernelConfig(
            qb_backend="native_warp_fused",
            qb_threads=256,
            metadata_backend="cute",
            quota_cache_items=4,
            quota_threads=256,
            quota_early_exit=True,
            packed_row_backend="warp",
        ),
    )
    with torch.no_grad():
        r.projection_weight.normal_(std=0.05)
    cu = torch.arange(b + 1, device="cuda", dtype=torch.int32) * 512
    stream = torch.cuda.current_stream()

    # The independent QB path has a smaller set of legal cache schedules.
    independent = BalancedRouter(
        d,
        e,
        top_k=k,
        device="cuda",
        backend="cute",
        autotune="off",
        affinity_precision="bf16_fp32",
        affinity_layout="row_broadcast",
        config=RoutingKernelConfig(
            qb_backend="native_warp_fused",
            qb_threads=256,
            metadata_backend="cute",
            quota_threads=256,
            packed_row_backend="warp",
        ),
    )
    independent.load_state_dict(r.state_dict())

    def prepare(router, fixed=False):
        def step():
            ids, w, inv = (
                pooled_route(router, x, 512, sinkhorn_history="factors")
                if fixed
                else router(x, cu_seqlens=cu)
            )
            return (
                ids,
                inv,
                w,
                *torch.autograd.grad(w, (x, *router.parameters()), w.detach()),
            )

        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            vals = step()
        return graph, vals

    graphs = [prepare(r, True), prepare(r), prepare(independent)]
    for name, lens in [("equal", [512] * b), ("ragged", [0, 63, 704, 1281] * (b // 4))]:
        cu.copy_(torch.tensor([0, *lens], dtype=torch.int32).cumsum(0))
        samples = [[], [], []]
        for g, vals in graphs:
            g.replay()
            _ids, inv, w, *grads = vals
            assert all(bool(v.isfinite().all()) for v in [w, *grads])
            torch.testing.assert_close(
                w.flatten()[inv].sum(-1), torch.ones(t, device="cuda")
            )
        for c in "012210120021201102" * 4:
            i = int(c)
            g = graphs[i][0]
            a, btime = [torch.cuda.Event(enable_timing=True) for j in range(2)]
            a.record()
            for _ in range(5):
                g.replay()
            btime.record()
            btime.synchronize()
            samples[i].append(a.elapsed_time(btime) / 5)
        print(
            "ROW",
            json.dumps(
                {
                    "t": t,
                    "b": b,
                    "e": e,
                    "d": d,
                    "layout": name,
                    "paths": ["fixed_512", "segmented_pooled", "independent"],
                    "cols": [int(vals[0].size(1)) for _, vals in graphs],
                    "medians": [statistics.median(a) for a in samples],
                    "samples": samples,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        measure(51200, 100, 100, 1024)
        measure(8192, 16, 32, 512)
