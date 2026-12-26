"""Measure O's save policy and seeded rounding separately in eight-block E128."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.experimental_dense_inductor import DenseScaleRounding
from rtx.experimental_eden_layers import EdenProjection

from . import compare_masked_updates as paired
from . import train_tuned_e128 as stack
from .train_tuned_e128 import job, read

KEYS = ("bf16", "columns", "seeded")


@contextmanager
def rounding(opt, enabled):
    with job.packed.test.setup(opt) as legacy:
        extra = DenseScaleRounding(situ=False)

        def both(graph):
            legacy(graph)
            extra(graph)

        with config.patch(post_grad_custom_pre_pass=both if enabled else legacy):
            yield legacy, extra


def run(board, folder, keys=KEYS):
    opt = job.OPTS[board]
    a, ids, held, ref = stack.load(opt, 741)
    out = read(folder / "nv.json")["out"]
    packed = out["phases"]["columns"]["plan"]
    control = out["phases"]["matched"]["plan"]
    assert out["plan"] == packed and control == dict(
        packed, prepack=False, fwd=control["fwd"]
    )
    log = {
        "bindings": {},
        "modes": {},
        "seed": a.seed,
        "opt": opt,
        "device": ref["device"],
    }
    writer = stack.publication(a, ids, held, ref, folder, False, log)
    original = stack.bound

    def create(k):
        torch.compiler.reset()
        log["bindings"][k] = []

        def model(args, phase, cache, bindings):
            net = original(args, phase, cache, bindings)
            if k == "bf16":
                x = stack.search.inputs().requires_grad_()
                rng = torch.cuda.get_rng_state()
                for layer in net.layers:
                    att = layer.self_attn
                    att.out_proj = EdenProjection(
                        att.out_proj.weight, gradient_policy="direct", prepack=False
                    )
                    result = stack.search.bind_out(att, x, cache)
                    assert (
                        asdict(result.config) == control
                        and result.evaluated_trials == 0
                    )
                    assert result.tuning_evidence["qualification_trials"] == 0
                assert torch.equal(rng, torch.cuda.get_rng_state())
            return net

        with (
            rounding(opt, k == "seeded") as (legacy, extra),
            patch.object(stack, "bound", model),
        ):
            t = stack.arm(a, ids, folder, writer, log["bindings"][k])
        assert legacy.counts["o"] == 8 * int(k == "bf16")
        assert extra.counts["projections"] == 8 * int(k == "seeded")
        assert (
            legacy.counts["qkv"]
            == legacy.counts["shared"]
            == legacy.counts["routed"]
            == 8
        )
        log["modes"][k] = {
            "base": dict(legacy.counts),
            "extra": dict(extra.counts),
            "plan": control if k == "bf16" else packed,
        }
        stack.validate(t, ref, "B")
        return t

    def check(arms):
        t = arms["bf16"]
        for key, other in arms.items():
            assert other.history == ref["history"]["B"][: other.cursor]
            assert not other.opt.repaired and not other.opt.flags.any()
            if key != "bf16":
                job.packed.test.verify_state(t, other)
        return t.history[-1]

    with (
        patch.object(job.job.Replay, "pool", torch.cuda.graph_pool_handle()),
        patch.object(paired, "REPEATS", 16),
    ):
        result = paired.interleave(keys, opt == "muon", create, check)
    print(result["pairs"], flush=True)
    return {**result, **log}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--challenger",
        choices=KEYS[1:],
        help="Run a two-arm comparison on memory-constrained cards",
    )
    args = p.parse_args()
    keys = ("bf16", args.challenger) if args.challenger else KEYS
    path = args.folder / (
        f"output.{keys[1]}.json" if args.challenger else "output.json"
    )
    if path.exists():
        raise FileExistsError(path)
    job.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        doc = run(args.board, args.folder, keys)
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False)
