"""Equal-budget activation searches for both formats with W available."""

import argparse
import json
import random
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import compare_projection_weight_supply as job


def options(key):
    if key == "mx":
        return list(product((8, 4, 16), (6, 4), (4, 8)))
    return list(product((4, 8), (7168, 4096, 6144, 6800, 7680, 8192), (4,)))


def variant(key, spec, inputs, fresh):
    if key == "nv":
        with patch.object(job, "X_PLAN", spec):
            return job.capture(key, inputs, fresh)
    base = job.schedules

    def schedule(i, problem):
        f, b = base(i, problem)
        warps, waves, vec = spec
        quant = replace(
            f.quant,
            num_warps=warps,
            persistent_waves=waves,
            quant_vec=vec,
            load_bits=16 * vec,
        )
        return replace(f, quant=quant, weight_quant=f.resolved_weight_quant()), b

    with patch.object(job, "schedules", schedule):
        return job.capture(key, inputs, fresh)


def screen(arms, n, reverse):
    samples = {name: [] for name in arms if not name.endswith("_fresh")}
    rng = random.Random(1345 + int(reverse))
    events = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(12)
    ]
    for j in range(20):
        for name in rng.sample(list(samples), len(samples)):
            f, b, _, _ = arms[name][n]
            f.replay()
            b.replay()
            for a, m, z in events:
                a.record()
                f.replay()
                m.record()
                b.replay()
                z.record()
            events[-1][-1].synchronize()
            if j >= 4:
                samples[name].append(
                    sum(a.elapsed_time(m) for a, m, _ in events) * 1000 / (12 * n)
                )
    return samples


def run(reverse):
    torch.manual_seed(1331)
    inputs = [
        tuple(
            torch.randn(rows, 512, device="cuda")
            .mul_(s)
            .bfloat16()
            .requires_grad_(j < 2)
            for j, (rows, s) in enumerate(((4096, 1), (512, 0.02), (4096, 0.01)))
        )
        for _ in range(8)
    ]
    arms, ops = {}, {}
    for key in ("nv", "mx") if reverse else ("mx", "nv"):
        fresh = job.registered.capture("early" if key == "nv" else "mx", inputs, (1, 8))
        arms[key + "_fresh"] = fresh
        for i in list(range(12))[:: -1 if reverse else 1]:
            label = f"{key}_{i}"
            ops[label], modes = variant(key, options(key)[i], inputs, fresh)
            arms[label] = modes["ready"]
    # All X packers must agree with the registered dynamic reference.
    for seed in (1332, 1333):
        for i in range(12):
            check = {k + "_fresh": arms[k + "_fresh"] for k in ("mx", "nv")}
            chosen = {k: ops[f"{k}_{i}"] for k in ("mx", "nv")}
            for k, steps in chosen.items():
                check[k + "_ready"] = arms[f"{k}_{i}"]
                # Validate Y against the original full dynamic forward.
                with torch.no_grad():
                    torch.manual_seed(seed)
                    for (x, w, dy), (update, _, _) in zip(inputs, steps, strict=True):
                        x.normal_()
                        w.normal_(std=0.02)
                        dy.normal_(std=0.01)
                        update()
                    for n in (1, 8):
                        f, _, expected, _ = check[k + "_fresh"][n]
                        f.replay()
                        g, _, actual, _ = check[k + "_ready"][n]
                        g.replay()
                        assert all(
                            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                            for a, b in zip(expected, actual, strict=True)
                        )
    scores = {}
    result = {}
    winner = {}
    for n in (8, 1) if reverse else (1, 8):
        scores[n] = screen(arms, n, reverse)
        winner[n] = {
            k: min(range(12), key=lambda i, k=k, n=n: median(scores[n][f"{k}_{i}"]))
            for k in ("mx", "nv")
        }
        print(n, winner[n], flush=True)
    for n in (8, 1) if reverse else (1, 8):
        subset = {k + "_fresh": arms[k + "_fresh"] for k in ("mx", "nv")}
        held = {}
        for k, i in winner[n].items():
            held[k], modes = variant(k, options(k)[i], inputs, subset[k + "_fresh"])
            subset.update({k + "_" + mode: graphs for mode, graphs in modes.items()})
        job.check(inputs, subset, held, 1336 + n)
        result[n] = job.measure(subset, n, reverse)
        job.check(inputs, subset, held, 1346 + n)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "results": result,
        "winner": winner,
        "us": scores,
        "options": {k: options(k) for k in ("mx", "nv")},
        "comparisons": job.PAIRS,
        "grad": job.registered.registered.CONFIG,
        "nv": job.registered.FRONT_PACK.key,
        "mx": 1,
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, job.__file__, job.study.__file__))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.reverse)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
