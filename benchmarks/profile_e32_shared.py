"""Trace matched fullgraph H512 shared SiTU forward/backward graph pairs."""

import argparse
import json
from pathlib import Path

import torch

from . import compare_situ_mx as pair
from . import tune_situ_h128_front as front

ROOT = Path("docs/nvfp4_goal/quant_prep/e32_decoder/stack")


def setup(board):
    study = json.loads((ROOT / f"stack{board}.json").read_text())
    assert str(torch.cuda.get_device_properties(0).uuid) == study["device"]
    assert str(torch.__version__) == study["torch"]
    args, dy = front.inputs(study["tokens"], 512, "shared", 8114)
    return study, args, dy


def run(board):
    study, args, dy = setup(board)
    ref = pair.oracle(args, None, None, dy)
    captures = {}
    for key in ("mx", "nv"):
        torch.compiler.reset()
        op = front.operator(key, "shared", study["selected"]["shared" + key], args)
        captures[key] = pair.capture(op, args, dy)
        torch.manual_seed(321)
        print(key, pair.screen(captures[key], ref), flush=True)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for key, (f, b, _, _) in captures.items():
        with torch.cuda.nvtx.range("shared_" + key):
            for _ in range(24):
                f.replay()
                b.replay()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=int, choices=(0, 1))
    a = parser.parse_args()
    front.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.board)
