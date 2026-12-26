"""Trace twelve real NVFP4 updates per E32 sequence adjoint schedule."""

import argparse
import json
from unittest.mock import patch

import torch

from . import compare_sequence_history as compare


def trace(board):
    opt = ("adamw", "muon")[board]
    record = json.loads(
        (
            compare.base.archive.CONTROL.parent / "out_mean" / f"{opt}741.json"
        ).read_bytes()
    )
    history = record["history"]["qko_dx"]

    def measure(keys, reverse, create, validate):
        names = [k for k in keys if k.startswith("nv")]
        arms = {k: create(k) for k in (names[::-1] if reverse else names)}
        assert all(v.history == history[:12] for v in arms.values())
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for k, arm in arms.items():
            with torch.cuda.nvtx.range("updated_" + k):
                arm.advance(12)
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        for k, arm in arms.items():
            assert arm.history == history[:24]
            print("verified", k, arm.cursor, flush=True)
        return {}

    with patch.object(compare.base.timing, "interleave", measure):
        compare.run(board, bool(board))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    args = p.parse_args()
    compare.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        trace(args.board)
