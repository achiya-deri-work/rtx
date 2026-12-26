"""Exercise both SiTU draws under the real Torch 2.15 CUDA graph lowering."""

import pytest
import torch
from torch._inductor import config

from benchmarks.situ_partner_rng import TrainingSeeds, dense, routed


def tensors(tokens, width, hidden, experts, routes):
    def partner(m, k):
        return (
            torch.randint(0, 256, (m, k // 2), device="cuda", dtype=torch.uint8),
            torch.full((m, k // 16), 0.125, device="cuda", dtype=torch.float8_e4m3fn),
            torch.full((1,), 0.00390625, device="cuda"),
        )

    def gradient(m, n):
        return torch.rand(m, n // 16, device="cuda", dtype=torch.bfloat16)

    f = torch.ones(1, device="cuda")
    if experts > 1:
        slots = tokens * routes
        rows = slots // experts
        return (
            partner(slots, hidden),
            partner(slots, width),
            torch.randperm(slots, device="cuda").view(tokens, routes),
            torch.rand(slots, device="cuda"),
            gradient(experts * width, rows),
            gradient(tokens, width),
            gradient(slots, 2 * hidden),
            gradient(experts * 2 * hidden, rows),
            f,
        )
    return (
        partner(width, hidden),
        partner(tokens, hidden),
        partner(2 * hidden, width),
        partner(tokens, width),
        gradient(width, tokens),
        gradient(tokens, width),
        gradient(tokens, 2 * hidden),
        gradient(2 * hidden, tokens),
        f,
    )


def capture_inputs(data, experts):
    a, b, c, d, g, h, j, k, peak = data
    pre = torch.rand(128, device=peak.device)
    sizes = [512, g.numel(), h.numel(), j.numel(), k.numel()]
    signs, r0, r1, r2, r3 = torch.rand(sum(sizes), device=peak.device).split(sizes)
    u, v, w, z = signs.view(4, 128).unbind()
    if experts > 1:
        down = routed._reuse_pack(
            [*a, u, g, peak, r0.view_as(g), d],
            [h, peak, r1.view_as(h), peak, c],
            experts,
            False,
            True,
            "64x32x128",
            False,
        )
        gate = routed._reuse_pack(
            [*b, z, k, peak, r3.view_as(k)],
            [j, peak, r2.view_as(j), peak],
            experts,
            True,
            True,
            "64x64x256",
            False,
        )
    else:
        down = dense._join_pair(
            [*a, v, h, peak, r1.view_as(h)],
            [*b, u, g, peak, r0.view_as(g)],
            1,
            "projection",
            "16x16",
            "16x16",
            0,
            False,
            "64x64x256",
        )
        gate = dense._join_pair(
            [*c, w, j, peak, r2.view_as(j)],
            [*d, z, k, peak, r3.view_as(k)],
            1,
            "gate_up",
            "16x16",
            "16x16",
            0,
            False,
            "64x64x256",
        )
    return pre, *down, *gate, signs, torch.rand(128, device=peak.device)


@pytest.mark.parametrize(
    "tokens,width,hidden,experts,routes",
    [
        (32768, 768, 512, 1, 1),
        (4096, 512, 1280, 1, 1),
        (8192, 1024, 2560, 1, 1),
        (32768, 768, 128, 128, 4),
        (4096, 512, 128, 32, 4),
        (7680, 768, 128, 36, 6),
        (8192, 1024, 128, 64, 8),
    ],
)
def test_situ_compiled_activities(tokens, width, hidden, experts, routes):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120")
    torch.manual_seed(885)
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        data = tensors(tokens, width, hidden, experts, routes)
        graphs = []
        role = "routed" if experts > 1 else "shared"
        for active in (False, True):
            torch._dynamo.reset()
            rewrite = TrainingSeeds((role,) if active else ())
            with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
                fn = torch.compile(
                    capture_inputs,
                    fullgraph=True,
                    dynamic=False,
                    options={"triton.cudagraphs": False},
                )
                fn(data, experts)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    result = fn(data, experts)
                assert rewrite.counts[role] == int(active)
                graphs.append((graph, result))
        for i in range(3):
            for gradient in data[4:8]:
                gradient.uniform_()
                if i == 1:
                    gradient[::4].zero_()
            init = torch.cuda.get_rng_state()
            graphs[0][0].replay()
            expected = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(init)
            graphs[1][0].replay()
            assert torch.equal(torch.cuda.get_rng_state(), expected)
            assert not torch.equal(init, expected)
            for idx, (a, b) in enumerate(zip(graphs[0][1], graphs[1][1], strict=True)):
                assert a.shape == b.shape and a.dtype == b.dtype
                assert torch.equal(
                    a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
                ), idx
