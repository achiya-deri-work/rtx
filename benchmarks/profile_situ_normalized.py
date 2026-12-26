"""Trace normalized E32 expert graphs with the SiTU Nsight Systems reporter."""

import argparse

import torch

from .compare_situ_down_save import variant
from .compare_situ_one_pass import capture, config, inputs, oracle, screen


def collect(idx, tag):
    shape, *_ = config(idx)
    args, ids, inv, dy = inputs(shape)
    forward, ctx = variant(idx, tag)

    def layer(x, g, w, v):
        return forward(x, g, w, (ids, v, inv))

    torch.compiler.reset()
    with ctx:
        torch.manual_seed(712)
        graphs = capture(layer, args, dy)
    print(idx, tag, screen(graphs, oracle(args, ids, inv, dy)), flush=True)
    return graphs, (args, ids, inv, dy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indices", type=int, nargs="+")
    parser.add_argument("--tag", default="mixed_stream")
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        live = {i: collect(i, a.tag) for i in a.indices}
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for i, (graphs, _) in live.items():
            for _ in range(12):
                for phase, g in zip(("f", "b"), graphs[:2], strict=True):
                    with torch.cuda.nvtx.range(f"situ_{i}_{a.tag}_{phase}"):
                        g.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
