"""Isolate 252M decoder Sinkhorn from conditional repair for counter replay."""

import torch

from rtx._routing_execution import run_backward, run_forward
from rtx.routing import RoutingKernelConfig


def main():
    torch.manual_seed(711)
    x, dy = torch.randn(2, 8192, 128, device="cuda")
    configs = [
        RoutingKernelConfig().to_token(),
        RoutingKernelConfig(
            flat_row_backend="warp",
            flat_column_shards_forward=32,
            flat_column_shards_backward=32,
        ).to_token(),
    ]

    def one(spec):
        logp, history = run_forward(x, 4, 5, tuple(spec))
        return logp, run_backward(dy, history, 4, 5, tuple(spec))

    reference = [one(spec) for spec in configs]
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    actual = [one(spec) for spec in configs]
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    for a, b in zip(actual, reference, strict=True):
        for x1, x2 in zip(a, b, strict=True):
            torch.testing.assert_close(x1, x2, rtol=0, atol=0)
    for base, parallel in zip(*actual, strict=True):
        torch.testing.assert_close(base, parallel, atol=2e-5, rtol=2e-5)
        print("max absolute change", (base - parallel).abs().max().item())


if __name__ == "__main__":
    main()
