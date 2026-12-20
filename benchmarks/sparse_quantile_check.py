"""Screen column radix widths and compare with a sorted FP32 reference."""

import json
import sys
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import sample
from rtx.kernels.routing_selection import compile_quantile


def check(n, e, rank):
    x = torch.empty(n, e, device="cuda")
    y = x.new_empty(e)
    rows = {}
    for threads, parallel in [
        (128, False),
        (256, False),
        (256, True),
        (512, True),
        (1024, True),
    ]:
        fn = compile_quantile(n, e, rank, threads, True, parallel)
        fn(x.flatten(), y)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            fn(x.flatten(), y)
        for value in [
            torch.zeros_like(x),
            torch.randint_like(x, -3, 4),
            torch.randn_like(x),
        ]:
            x.copy_(value)
            g.replay()
            expected = x.sort(0, descending=True).values[rank]
            torch.testing.assert_close(y, expected, atol=0, rtol=0)
        key = f"{threads}_{parallel}"
        rows[key] = [1000 * sample(g.replay, 50) for _ in range(5)]
        print(n, key, rows[key][-1])
    return rows


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(841)
        data = {
            str(n): check(n, e, k)
            for n, e, k in [
                (7680, 60, 512),
                (3072, 36, 512),
                (8191, 32, 0),
                (1027, 17, 1026),
            ]
        }
        Path(sys.argv[1]).write_text(json.dumps(data))
