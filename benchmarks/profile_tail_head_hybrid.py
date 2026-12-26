"""Replay identical post-warmup NVFP4 states to price five vs 8+2 Muon."""

import argparse
import importlib.util
import json
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import profile_tail_precision as bench
from . import tail_head_hybrid as b

job = b.job
study = b.study


def update(direction, group, *, mode):
    """Strip all diagnostic reductions, preserving the applied BF16 direction."""
    orig = b.reference.ordinary
    if mode == "all":
        tall = direction.size(1) > direction.size(2)
        x = orig(direction, {**group, "ns_steps": 8})
        if tall:
            x = x.mT
        for _ in range(2):
            g = torch.bmm(x, x.mT)
            z = torch.baddbmm(g, g, g, beta=-1.5, alpha=0.5)
            x = torch.baddbmm(x, z, x, beta=2.0)
        return x.mT if tall else x
    y = orig(direction, group)
    if mode == "five" or y.shape[1:] != (64, 512):
        return y
    if mode not in b.MODES or len(y) != 384:
        raise ValueError("Expected 16 QKV groups")
    tail = y[24:]
    x = b.finish(tail, group["ns_coefficients"])
    if mode == "matched":
        scale = b.per_head_norm(tail) / b.per_head_norm(x).clamp_min(1e-20)
        x = (x.float() * scale[:, None, None]).bfloat16()
    tail.copy_(x)
    return y


def run(args):
    spec = importlib.util.spec_from_file_location("paired_bench", args.helper)
    paired = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paired)
    root = args.root
    seed = args.seed
    ref = b.control(root, "pre", seed)
    if ref["board"] != job.board():
        raise ValueError("Expected original board")
    identity = sha256(b.h.path(root, "pre", seed).read_bytes()).hexdigest()
    ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
    with (
        patch.object(bench.base, "read", return_value=(ref, identity)),
        patch.object(job, "optimizer", b.h.heads),
    ):
        r = bench.base.Runner(root, "pre", seed, ids)
    snapshot = [x.detach().clone() for x in r.tensors]
    state = job.digest(r.tensors)
    original = r.runner
    rng = r.rng

    @torch.no_grad()
    def reset():
        torch._foreach_copy_(r.tensors, snapshot)
        torch.cuda.set_rng_state(rng)
        r.rng = rng
        r.position = 400
        r.results = []

    # First verify the baseline from 401 through 500, including both readouts.
    for _ in range(100):
        r.update()
    r.verify()
    graphs = {"five": original}
    phases = {}
    for mode in ("five", *args.modes):
        reset()
        with patch.object(job.grouped, "orthogonalize", partial(update, mode=mode)):
            if mode != "five":
                runner = job.replay.Replay(original.step, ids[400], warmup=2)
                for i in range(3):
                    runner(ids[400 + i])
                graphs[mode] = runner
            reset()
            r.runner = graphs[mode]
            phases[mode] = bench.phases(r)
            phases[mode]["state418"] = phases[mode].pop("state518")
            print(mode, phases[mode]["median"], flush=True)
    if len({v["state418"] for v in phases.values()}) != len(phases):
        raise ValueError("Inactive update")
    for mode in args.modes:
        names = {"A": "five", "B": mode}
        if seed % 2 == 0:
            names = {"A": mode, "B": "five"}

        def prepare(key, names=names):
            reset()
            r.runner = graphs[names[key]]

        rec = paired.measure(
            r.update,
            r.update,
            metadata={
                **names,
                "seed": seed,
                "board": job.board(),
                "command": sys.argv,
                "state400": state,
                "ref": identity,
                "source": sha256(
                    Path(__file__).read_bytes()
                    + bench.fingerprint().encode()
                    + b.source().encode()
                ).hexdigest(),
                "helper": sha256(args.helper.read_bytes()).hexdigest(),
                "boundary": "Full NVFP4 training updates 401–406. Reset to the same step 400 parameters, optimizer state, token sequence and RNG for every six-update sample.",
            },
            gap=4,
            warmup=1,
            repeats=6,
            prepare=prepare,
            observe=bench.base.observe,
        )
        rec["phases"] = {k: phases[k] for k in names.values()}
        print(mode, rec["summary"], flush=True)
        with (root / b.DEST / f"timing-{mode}-{seed}.json").open("x") as f:
            json.dump(rec, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=study.SEEDS, required=True)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--modes", nargs="+", choices=(*b.MODES, "all"), required=True)
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    a = p.parse_args()
    study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), study.recipe():
        run(a)
