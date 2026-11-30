"""Stream isolation, inference/training transitions and allocator lifetime on SM120."""

import json

import pytest
import torch

from rtx import flash_attention


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


def _inputs(seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = (
        torch.randn(192, h, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
        .requires_grad_()
        for h in (8, 2, 2)
    )
    sink = torch.randn(q.shape[:-1], device=q.device, generator=rng).requires_grad_()
    offsets = torch.tensor([0, 63, 192], dtype=torch.int32, device=q.device)
    dout = torch.randn(q.shape, dtype=q.dtype, device=q.device, generator=rng)
    return (q, k, v, sink, offsets, dout)


def _forward(tensors, with_sink):
    q, k, v, sink, offsets, _ = tensors
    return flash_attention(q, k, v, cu_seqlens_q=offsets, cu_seqlens_k=offsets,
                           max_seqlen_q=129, max_seqlen_k=129, causal=True,
                           sink_logit=sink if with_sink else None)


def _train(tensors, with_sink):
    out = _forward(tensors, with_sink)
    grads = torch.autograd.grad(out, tensors[:4] if with_sink else tensors[:3], tensors[-1])
    return (out.detach(), *grads)


def test_two_streams_and_inference_first_use():
    # Use the same geometry on both streams so they reuse compiled kernels.
    batches = [_inputs(924), _inputs(155)]
    with torch.inference_mode():
        for batch in batches:
            for with_sink in (False, True):
                _forward(batch, with_sink)
    expected = [_train(batch, i == 1) for i, batch in enumerate(batches)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    default_stream = torch.cuda.current_stream()
    outputs = []
    for i, (stream, batch) in enumerate(zip(streams, batches, strict=True)):
        stream.wait_stream(default_stream)
        with torch.cuda.stream(stream):
            # An async producer precedes attention and consumers read all gradients.
            produced = tuple(t.clone() for t in batch)
            outputs.append(tuple(t.clone() for t in _train(produced, i == 1)))
    for stream in streams:
        default_stream.wait_stream(stream)
    for actual, reference in zip(outputs, expected, strict=True):
        for a, r in zip(actual, reference, strict=True):
            torch.testing.assert_close(a, r, atol=0.002, rtol=0.01)


def test_repeated_training_releases_live_cuda_storage():
    batch = _inputs(370)
    for i in range(8):
        _train(batch, bool(i % 2))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = [torch.cuda.memory_allocated()]
    reserved = [torch.cuda.memory_reserved()]
    for _ in range(4):
        for i in range(16):
            _train(batch, bool(i % 2))
        torch.cuda.synchronize()
        samples.append(torch.cuda.memory_allocated())
        reserved.append(torch.cuda.memory_reserved())
    print(json.dumps({"live_bytes": samples, "reserved_bytes": reserved,
                      "peak_allocated": torch.cuda.max_memory_allocated()}))
    assert samples == [samples[0]] * len(samples)
