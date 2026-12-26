"""Fullgraph D512 SiTU token panels against MXFP8 and the same NVFP4 recipe."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_d512_directions as study
from . import d512_adjoint as layer


def capture(ref, plans, mode, args, dy, policy):
    torch.compiler.reset()
    torch.manual_seed(321)
    m = args[0].shape[0]
    hint = study.full.BackwardDraws(study.perf.layers.Layout(), m)
    hint.expected = hint.expected[:1]
    op = study.dense_fn(mode, "situ", plans[mode]["situ"], ref, m)
    with (
        config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=hint,
        ),
        study.space.dispatch(plans),
        layer.dispatch(*policy) if policy else nullcontext(),
    ):
        return study.pair.capture(op, args, dy)


def replay(arm):
    f, b, y, gs = arm
    torch.manual_seed(991)
    f.replay()
    b.replay()
    return (y, *gs, torch.cuda.get_rng_state())


def run(reference, dest, policy, gu_tile):
    ref, plans, hashes = study.frozen.load(
        reference, study.ROOT / "trials" / reference.stem
    )
    if ref["board"] != study.perf.job.board():
        raise ValueError("Changed GPU")
    m = ref["setup"]["batch"] * 512
    args, _, (dy,) = study.frozen.tuning.inputs("mx", "situ", m, 512, 1280, 873)
    oracle = study.float_reference("situ", args, dy)
    arms = {}
    checks = {}
    reverse = ref["setup"]["reverse"]
    for name in ("mx", "prior", "nv")[:: -1 if reverse else 1]:
        if name == "nv" and gu_tile:
            plans["nv"]["situ"]["gu_dw_tile"] = gu_tile
        arms[name] = capture(
            ref,
            plans,
            "mx" if name == "mx" else "nv",
            args,
            dy,
            policy if name == "nv" else None,
        )
        torch.manual_seed(321)
        checks[name] = study.pair.screen(arms[name], oracle)
        print("READY", name, checks[name][0], flush=True)
    del oracle
    observations = [study.perf.devices.observe()]
    results = {}
    for control in ("mx", "prior"):
        order = (control, "nv")[:: -1 if reverse else 1]
        pair = study.pair.measure(arms, order, replays=12)
        ratios, speed = study.pair.speed(
            [
                [(("mx" if key == control else "nv"), *t) for key, *t in group]
                for group in pair["groups"]
            ]
        )
        print(control, "vs panels", speed, ratios, flush=True)
        results[control] = dict(**pair, ratios=ratios, speed=speed)
        observations.append(study.perf.devices.observe())
    # Repeat with changed data, then force zeros through the scale fallback.
    verified = []
    for case in ("ordinary", "fresh", "zeros"):
        with torch.no_grad():
            if case == "fresh":
                torch.manual_seed(811)
                args[0].normal_(std=0.4)
                dy.normal_(std=0.01)
            elif case == "zeros":
                dy[::7].zero_()
                args[0][::11].zero_()
            a, b = replay(arms["prior"]), replay(arms["nv"])
            if not all(torch.equal(x, y) for x, y in zip(a, b, strict=True)):
                raise ValueError(
                    (case, [int((x != y).sum()) for x, y in zip(a, b, strict=True)])
                )
        verified.append(case)
    with dest.open("x") as f:
        json.dump(
            {
                "tokens": m,
                "policy": policy,
                "gu_tile": gu_tile,
                "verified": verified,
                "checks": checks,
                "results": results,
                "observations": observations,
                "identity": {
                    "board": ref["board"],
                    "torch": str(torch.__version__),
                    "trials": hashes,
                    "reference": study.frozen.digest(reference),
                    "source": study.frozen.digest(Path(__file__)),
                    "implementation": study.frozen.digest(Path(layer.__file__)),
                },
            },
            f,
            indent=1,
            allow_nan=False,
        )
    print("PASS", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--corrected", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--gu-tile", choices=("64x128", "64x64"))
    a = p.parse_args()
    study.perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), study.perf.batch.mixed.experiment():
        run(a.reference, a.dest, (a.rows, a.corrected, a.stream), a.gu_tile)
