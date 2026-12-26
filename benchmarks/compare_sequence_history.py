"""Matched E32 updates with a fixed sequence Sinkhorn column backward schedule."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_sequence_history as probe
from . import qualify_eden_dx_fit as study

base = study.base
KEYS = ("mx", "nv", "mx_stage", "nv_stage")
PLAN = (8, 0, True)


def capture(a, ids, ref, key):
    staged = key.endswith("_stage")
    calls = []

    def bind(n, e, k, length, steps, threads, groups, backward):
        if backward:
            assert (n, e, k, length, steps, threads, groups) == (
                8192,
                32,
                4,
                512,
                5,
                128,
                4,
            )
            calls.append(n)
        args = (n, e, k, length, steps, threads, groups, backward)
        if staged:
            assert probe.sequence.gradient_plan(*args) == (PLAN if backward else None)
            return probe.original(*args)
        return probe.compile_pair(*args, None)

    with patch.object(probe.sequence, "compile_fixed", bind):
        if key.startswith("mx"):
            arm, _ = base.capture(a, "mx", ids, ref)
        else:
            arm = study.capture(a, ids, ref)
    assert (
        len(calls) >= a.depth
        and arm.init == ref["init"]
        and arm.replay.graph is not None
    )
    for layer in arm.model.layers:
        assert not layer.self_attn.causal and layer.self_attn.qk_norm.eps == 1e-6
        assert layer.mlp.sinkhorn_length == a.seq
    return arm


def run(board, reverse):
    a, ids, ref, meta, plan = study.setup(board, 741)
    original = (
        base.archive.CONTROL.parent / "out_mean" / f"{a.opt}741.json"
    ).read_bytes()
    control = json.loads(original)
    assert meta == control["meta"] and plan == control["plan"]

    def create(key):
        return capture(a, ids, ref, key)

    def validate(arms):
        scores = {}
        for key, arm in arms.items():
            c = "mx" if key.startswith("mx") else "qko_dx"
            assert arm.history == control["history"][c][: arm.cursor], (key, arm.cursor)
            scores[key] = arm.check(ids[a.steps :])
        for k in ("mx", "nv"):
            first, second = arms[k], arms[k + "_stage"]
            assert scores[k] == scores[k + "_stage"] and torch.equal(
                first.rng, second.rng
            )
            base.archive.job.equal(first.opt.state(), second.opt.state())
        return scores

    result = base.timing.interleave(KEYS, reverse, create, validate)
    sources = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                study.__file__,
                probe.__file__,
                probe.sequence.__file__,
                base.timing.__file__,
                "rtx/kernels/routing_sequence_grad.py",
            ),
        )
    }
    return dict(
        result,
        meta=meta,
        runtime=True,
        plan=PLAN,
        reverse=reverse,
        source=sources,
        archive=sha256(original).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = run(args.board, bool(args.board) ^ args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
