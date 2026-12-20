"""Compare the static column pass against the original sharded reduction."""

import json
import sys
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import sample
from rtx.kernels.routing_flat import compile_flat_shards


def run(n, e, k, mode):
    def rand(count):
        return torch.randn(count, device="cuda")

    fwd = mode == "forward"
    src = rand(n * e)
    shift = rand(n if fwd else 1)
    history = rand(2 * n * e)
    graphs = []
    outputs = []
    for cache in (False, True):
        fn = compile_flat_shards(n, e, k, 1, 128, 4, 8, mode, cache)
        args = (
            src,
            shift,
            rand(e if fwd else 1),
            history.clone(),
            torch.zeros_like(src),
            shift,
            rand(e * 8),
        )
        outputs.append(args)
        fn(*args, 0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            fn(*args, 0)
        graphs.append(graph)
    for _ in range(3):
        src.normal_()
        for g in graphs:
            g.replay()
        for idx in [2, 3, 6] if fwd else [4, 6]:
            torch.testing.assert_close(outputs[0][idx], outputs[1][idx], rtol=0, atol=0)
    times = [[1000 * sample(g.replay, 40) for g in graphs] for _ in range(6)]
    print(n, e, mode, times[-1])
    return times


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(841)
        r = {
            f"{n}_{e}_{m}": run(n, e, k, m)
            for n, e, k in [
                (7680, 60, 4),
                (4096, 32, 4),
                (1024, 16, 4),
                (3072, 36, 6),
                (8192, 64, 4),
            ]
            for m in ("forward", "backward")
        }
        Path(sys.argv[1]).write_text(json.dumps(r))
