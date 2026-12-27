"""Match independent 128-row solves and both physical NVFP4 layouts on replay."""

import pytest
import torch

from rtx.optim import _orthogonalize
from rtx.optim._gram import _variants
from rtx.optim._muon_schedule import Schedule, advance
from rtx.optim._publication import Group


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_routed_split():
    torch.manual_seed(172)
    pairs = []
    e = 4
    for shape in [(e, 512, 1024), (e, 1024, 256)] * 2:
        p = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        p.grad = torch.empty_like(p).normal_(std=0.003)
        pairs.append((p, torch.randn_like(p, dtype=torch.float32) * 0.03))
    pub = Group(pairs, True)
    for p, w in pub.writers:
        w.m = torch.randn_like(w.master) * 0.001
        w.gram = _variants(256, 1024, True)[1] if w.pack.gate else _variants(1024, 256, True)[0]
    clip = torch.tensor([0.87], device="cuda")
    rates = torch.tensor([0.999997, -0.00192], device="cuda")
    worker = torch.cuda.Stream()
    plan = Schedule(chunk=2, split=True, stages=4, poly_stages=3)

    def call():
        advance(pub, clip, rates, plan, worker, split_hidden=True)

    def replay(fn):
        expected = []
        for p, w in pub.writers:
            p.grad.normal_(std=0.003)
            g = p.grad.float() * clip
            m = w.m.lerp(g, 0.05)
            x = g.lerp(m, 0.95).bfloat16()
            blocks = x.view(-1, 128, 1024) if w.pack.gate else x.transpose(-1, -2).reshape(-1, 128, 1024)
            y = _orthogonalize(blocks, False, 5).float()
            d = y.view_as(x) if w.pack.gate else y.view(e, 256, 1024).transpose(-1, -2)
            expected.append((m, w.master * rates[0], d * rates[1]))
        fn()
        for (_, w), (m, decayed, delta) in zip(pub.writers, expected, strict=True):
            torch.testing.assert_close(w.m, m, atol=1e-9, rtol=1e-6)
            error = (w.master - decayed - delta).norm() / delta.norm()
            assert error < 0.002, error
            payload = w.payload.clone()
            w.encode(w.master.bfloat16())
            assert torch.equal(w.payload, payload)
            assert w.next.item() == w.master.bfloat16().abs().amax().item()
        assert not pub.flags.any()

    replay(call)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for _ in range(2):
        replay(graph.replay)
