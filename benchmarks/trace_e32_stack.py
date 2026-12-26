"""Replay archived E32 steps under Nsight Systems, including masked-byte runs."""

import argparse
import json
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import compare_situ_e32_decoder as decoder
from .profile_e32_shared import ROOT


def archived_run(board, *, masked=False):
    archive = ROOT / f"stackmxadamw{board}.json"
    screen = ROOT / f"stack{board}.json"
    if masked:
        base = ROOT.parents[2] / "masked_e32"
        archive = base / ("mlm741adamw0.json" if board == 0 else "mlm741muon1.json")
        if board == 0:
            screen = base / "maskstack0.json"
    record = json.loads(archive.read_text())
    assert record["screen_hash"] == sha256(screen.read_bytes()).hexdigest()

    return record, SimpleNamespace(
        tokens=record["tokens"],
        depth=6,
        opt=record["opt"],
        control="mx",
        reverse=record["reverse"],
        no_events=False,
        repeats=(record["steps"] - 12) // 16,
        seed=record["seed"],
        masked_bytes=masked,
        sinkhorn_scope="batch",
        cached_router=masked,
        registered=True,
        generic=False,
        stack=screen,
        out=None,
    )


def trace(board, *, masked=False):
    record, a = archived_run(board, masked=masked)

    def profile(a, ids, *, arm_factory):
        assert record["data"] == decoder.job.digest([ids[: a.steps]])
        assert record["validation"] == decoder.job.digest([ids[a.steps :]])
        arms = {k: arm_factory(a, k, ids) for k in record["history"]}
        for key, arm in arms.items():
            if masked:
                assert all(
                    layer.self_attn.causal is False for layer in arm.model.layers
                )
            assert (
                arm.init == record["init"]
                and arm.history == record["history"][key][:12]
            )
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for key, arm in arms.items():
            with torch.cuda.nvtx.range(("masked_" if masked else "decoder_") + key):
                arm.advance(12)
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        for key, arm in arms.items():
            assert arm.history == record["history"][key][:24]
            print("verified", key, arm.cursor, flush=True)
        return {}

    with patch.object(decoder.job, "compare", profile):
        decoder.main(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("--masked", action="store_true")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        trace(args.board, masked=args.masked)
