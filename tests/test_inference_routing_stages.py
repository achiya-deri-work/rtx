"""Inference reuses code for a route policy without sharing graph state."""

import gc
import weakref

import pytest
import torch

from rtx import _routing_hard as hard


def test_inference_key_scope():
    scores = torch.zeros((128, 32))
    key = (0, 11, 17, 128, 32, 4, 5, 64, True, 512, "native_warp", 128, 4, 256, True)
    assert hard._inference_key(key, scores) is None
    with torch.inference_mode():
        original = hard._inference_key(key, scores)
        assert original is not None
        for i in range(len(key)):
            changed = tuple(v if j != i else str(v) + "!" for j, v in enumerate(key))
            assert (hard._inference_key(changed, scores) == original) == (i == 2)
        assert hard._inference_key(key, scores.T) != original


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("backend", ["torch", "native_warp"])
@torch.inference_mode()
def test_distinct_graphs_share_only_code(backend):
    hard._clear_runtime_caches()
    torch.manual_seed(714)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.rand((128, 32), device="cuda")

        def make(owner, rounds=64):
            return hard._get_plan(
                x, 4, 5, rounds, True, owner, 512, backend, 128, 4, 256, True
            )

        a, b = make(111), make(222)
        assert a.stages is b.stages and a.graph is not b.graph
        for field in ("current", "loads", "scores", "phase", "token", "tie"):
            assert getattr(a, field).data_ptr() != getattr(b, field).data_ptr()
        assert make(333, 16).stages is not a.stages
        other = torch.cuda.Stream()
        other.wait_stream(stream)
        with torch.cuda.stream(other):
            assert make(444).stages is not a.stages
        stream.wait_stream(other)
        z = torch.rand_like(x)
        first, second = a(x), b(z)
        assert not first.equal(second)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            left, right = a(x), b(z)
        for _ in range(3):
            x.uniform_()
            z.uniform_()
            graph.replay()
            assert left.equal(b(x)) and right.equal(a(z))
            assert left.data_ptr() != right.data_ptr()
            assert left.flatten().bincount(minlength=32).eq(16).all()
        ref = weakref.ref(a.stages)
        torch.cuda.synchronize()
        hard._clear_runtime_caches()
        assert not hard._inference_stages
        del a, b, graph
        gc.collect()
        assert ref() is None
