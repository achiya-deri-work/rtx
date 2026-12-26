"""Compare ordinary and zero-row stress draws on the same E32 graph pair."""

import argparse

import torch

from .compare_situ_axis_tiles import graphs
from .compare_situ_mx import oracle, screen
from .train_situ_axis_tiles import TAG


def trace(idx):
    live, (args, ids, inv, dy) = graphs(idx, ["third", TAG], False)
    torch.manual_seed(726)
    with torch.no_grad():
        for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
            t.normal_(std=std)
        x = args[0]
        zero_x = x.clone()
        zero_dy = dy.clone()
        zero_x[::9] = 0
        zero_dy[::11] = 0
        cases = [
            ("ordinary", x.clone(), dy.clone()),
            ("xzero", zero_x, dy.clone()),
            ("yzero", x.clone(), zero_dy),
            ("bothzero", zero_x, zero_dy),
        ]
    stream = torch.cuda.current_stream()
    changes = {}
    for tag, src, grad in cases:
        move = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(move, stream=stream):
            x.copy_(src)
            dy.copy_(grad)
        move.replay()
        changes[tag] = move
        expected = oracle(args, ids, inv, dy)
        for name in live:
            print(tag, name, screen(live[name], expected), flush=True)
            f, b, y, grads = live[name]
            torch.manual_seed(726)
            f.replay()
            b.replay()
            if name == "third":
                base = (y, *grads)
            else:
                torch.testing.assert_close((y, *grads), base, atol=0, rtol=0)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for tag, move in changes.items():
        for arm in ("third", TAG):
            move.replay()
            f, b, *_ = live[arm]
            for _ in range(12):
                for phase, op in (("f", f), ("b", b)):
                    with torch.cuda.nvtx.range(f"situ_{idx}_{tag}_{arm}_{phase}"):
                        op.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=int, choices=(0, 5))
    with torch.cuda.stream(torch.cuda.Stream()):
        trace(p.parse_args().index)
