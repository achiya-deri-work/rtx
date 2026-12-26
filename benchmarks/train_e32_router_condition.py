"""Matched E32 fixed-length training with global prices and learned sigmoid bias."""

import argparse
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.routing import BalancedRouter

from . import e32_route_overlap as ov
from . import situ_mx_output
from .compare_e32_saves import pack_rotary
from .e32_residual import Fold

job = ov.study.job
KEYS = ("base", "one", "offset_one")


def run(board):
    setup = job.study.setup
    held = None

    def prepare(*args):
        nonlocal held
        result = setup(*args)
        a, ids = result[:2]
        held = ids[a.steps :]
        return result

    schedule = ov.hard.hard_schedule_into
    inputs = BalancedRouter._affinity_inputs

    def shifted(self, x):
        x, w, t, g, b = inputs(self, x)
        return x, w, t, g, b - 2.0

    calls = {}
    sites = {}

    @contextmanager
    def apply(label):
        mode = label.split("_side_")[0][3:]
        assert mode in KEYS
        count = 0

        def assign(scores, ids, k, qb, rounds, *args):
            nonlocal count
            assert scores.shape == (8192, 32) and (k, qb, rounds) == (4, 5, 64)
            count += 1
            schedule(scores, ids, k, 5 if mode == "base" else 1, rounds, *args)

        with (
            patch.object(ov.hard, "hard_schedule_into", assign),
            patch.object(
                BalancedRouter,
                "_affinity_inputs",
                shifted if mode == "offset_one" else inputs,
            ),
        ):
            yield
        assert count >= 6, (label, count)
        calls.setdefault(label, []).append(count)

    capture = job.base.capture
    timing = job.base.timing.interleave

    def experiment(keys, reverse, create, validate):
        def init(label):
            fold = Fold("v4")
            with apply(label):
                if label.startswith("mx"):
                    with (
                        patch.object(ov.mx, "saved_situ_experts", situ_mx_output.saved),
                        patch.object(
                            job.base, "capture", partial(capture, mx_pass=fold)
                        ),
                    ):
                        arm = create(label)
                    assert fold.reused == 0
                else:
                    with (
                        patch.object(job.study, "E32SiTUBackward", return_value=fold),
                        pack_rotary(1) as compiler,
                    ):
                        arm = create(label)
                    assert compiler.counts["rotary"] == fold.reused == 6
            assert fold.sites == 6
            sites[label] = [fold.reused, fold.sites]
            return arm

        def check(arms):
            scores = {}
            for label, arm in arms.items():
                # NVFP4 consumes stochastic rounding draws. Match RNG within each precision.
                assert torch.equal(arm.rng, arms[label[:2] + "_base_side_count"].rng)
                with apply(label):
                    scores[label] = arm.check(held)
            return scores

        return timing(keys, reverse, init, check)

    labels = [f"{fmt}_{key}_side_count" for key in KEYS for fmt in ("mx", "nv")]
    with (
        patch.object(job.study, "setup", prepare),
        patch.object(job.base.timing, "interleave", experiment),
    ):
        d = ov.run(board, False, labels, [512, 2])
    return dict(
        d,
        sites=sites,
        calls=calls,
        device=str(torch.cuda.get_device_properties(0).uuid),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=[0, 1])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose fresh output")
    job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        result = run(a.board)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
