"""Trace the two E32 masked training arms with current per-sample routing."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_masked_e32_updates as stack

PRIOR = Path("docs/nvfp4_goal/masked_dense/refresh/rounding")


def trace(board, repair):
    record = json.loads((PRIOR / f"e32rnd{board}.json").read_bytes())

    def measure(keys, reverse, create, validate):
        reference = {"mx_repair": "mx_fast", "nv_repair": "nv_inline"}
        names = list(reference if repair else reference.values())
        arms = {k: create(k) for k in (names[::-1] if reverse else names)}
        for k, arm in arms.items():
            assert arm.history == record["history"][reference.get(k, k)][:12]
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for k, arm in arms.items():
            with torch.cuda.nvtx.range("updated_" + k):
                arm.advance(12)
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        for k, arm in arms.items():
            assert arm.history == record["history"][reference.get(k, k)][:24]
            print("verified", k, arm.cursor, flush=True)
        return {}

    with patch.object(stack.run, "interleave", measure):
        result = stack.compare(board, bool(board), rounding=True, repair=repair)
        assert result["ref"] == record["ref"]
        assert result["dense_counts"] == record["dense_counts"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("--repair", action="store_true")
    args = p.parse_args()
    stack.archive.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        trace(args.board, args.repair)
