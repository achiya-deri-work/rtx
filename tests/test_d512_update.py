"""Check D512 byte reductions and both gradient orientations across graph replays."""

import pytest
import torch

from benchmarks import d512_embedding as emb
from benchmarks import d512_rotary as rot
from benchmarks import tune_tail_thorough as tuning


@pytest.fixture
def sm120():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120")
    torch.manual_seed(844)
    with torch.cuda.stream(torch.cuda.Stream()):
        yield


@pytest.mark.parametrize("width", [512, 768, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_ordered(sm120, width, dtype):
    ids = torch.arange(1024, device="cuda").view(2, 512) % 7
    ids[0, 16:47] = 256
    ids[1, 0] = 242
    dy = torch.randn(2, 512, width, dtype=dtype, device="cuda")

    def run():
        return emb.ordered(dy, ids, 1, 32)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = run()
    for _ in range(2):
        graph.replay()
        ref = torch.zeros(257, width)
        for key, value in zip(
            ids.cpu().flatten().tolist(), dy.cpu().float().view(-1, width), strict=True
        ):
            ref[key].add_(value)
        assert torch.equal(result.cpu(), ref.bfloat16())
        ids.fill_(256)
        dy.normal_()


@torch.no_grad()
def test_both_axes(sm120):
    m = 8192
    args, extra, dy = tuning.inputs("nv", "rope", m, 512, 1280, 181)
    args[1].normal_()
    dummy = extra[0].view(-1)[:128]

    def run():
        return rot.transform(*args, *extra, *dy)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = run()
    for _ in range(2):
        graph.replay()
        grad, part = rot.rope.backward(*args, *extra, *dy, 16)
        out = rot.dw._dual_peaks_fake(grad.view(m, 1536), dummy, dummy)
        peaks = dummy.new_empty(2 * m * 1536 // 4096)
        rot.launch(
            rot.DualGradient(True, False),
            m,
            1536,
            grad,
            dummy,
            dummy,
            *out[:4],
            peaks,
            out[4],
        )
        for a, b in zip(result, (*out, part), strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        args[0][::2].zero_()
        for t in dy:
            t[1::2].zero_()
