"""Compare propagated and local dW error through a frozen Muon solve."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import masked_e32_spectrum as solve
from . import report_masked_e32_gradients as archive

study = solve.study
KEYS = ("dw", "dx", "nv")
ROLES = ("v", "o")
STEPS = tuple(t for t in archive.STEPS if t in (1, 16, 32, 64) or t >= 384)


def split(x, y, basis, weak):
    # Keep the reference tensor. Remove either component of the incoming
    # difference before any normalization or Newton-Schulz iterations.
    noise = y - x
    part = basis.mT @ ((basis @ noise) * weak[:, :, None])
    return y - part, x + part


def replay(x, actual, arms):
    u = solve.unit(x)
    basis, weak, live = solve.weak_basis(u)
    assert live.all()
    ref = [x, u]
    for _ in range(5):
        ref.append(solve.iterate(ref[-1]))
    ref.append(actual)
    rows = []
    for y, step in arms:
        major, minor = split(x, y, basis, weak)
        seq = [y, solve.unit(y)]
        for _ in range(5):
            seq.append(solve.iterate(seq[-1]))
        seq.append(step)
        measured = torch.stack(
            [
                solve.metrics(p, q, basis, weak, live)
                for p, q in zip(ref, seq, strict=True)
            ]
        )

        # Re-solve each independently with the same FP32 algorithm.
        def clean(z):
            z = solve.unit(z)
            for _ in range(5):
                z = solve.iterate(z)
            return z

        def energy(z):
            return z.square().sum((-1, -2))

        test = torch.stack(
            [
                energy(major - x),
                energy(minor - x),
                energy(clean(major) - ref[-2]),
                energy(clean(minor) - ref[-2]),
                energy(seq[-2] - step),
                energy(ref[-2] - actual),
            ],
            -1,
        )
        rows.append((measured, test))
    return tuple(torch.stack(parts).cpu().numpy() for parts in zip(*rows, strict=True))


def sources():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path, (__file__, study.__file__, solve.__file__, solve.trace.__file__)
        )
    }


def run(arm, a, ids, ref, meta, root):
    old, fields, logs = archive.read(archive.ROOT, a.opt, a.seed)
    assert meta == logs["meta"] and a.opt == "muon"
    study.reset(arm, a, ids, ref)
    results = {name: [] for name in ROLES}
    for t in STEPS:
        i = archive.STEPS.index(t)
        while arm.cursor < t - 1:
            arm.advance(min(t - 1 - arm.cursor, 93))
        saved = [v.detach().clone() for v in study.state(arm)]
        rng = arm.rng.clone()
        samples = []
        for key in ("all", *KEYS):
            study.restore(arm, saved, t - 1, rng)
            study.select(arm, key)
            arm.advance(1)
            assert arm.history[-1] == logs["logs"][i][key]
            look, actual, detail = solve.sample(arm, saved)
            samples.append(
                [
                    (x.float().clone(), y.clone())
                    for x, y in zip(look[:2], actual[:2], strict=True)
                ]
            )
            if key == "all":
                reference = detail
                assignments = solve.trace.verify_routes(arm)
                end = arm.rng.clone()
            else:
                study.job.equal(assignments, study.routes(arm))
                assert torch.equal(end, arm.rng)
                stat = torch.stack(
                    [solve.trace.stats(reference[f], detail[f]) for f in fields]
                )
                np.testing.assert_array_equal(
                    stat.cpu().numpy(), old[i, archive.KEYS.index(key)]
                )
        assert arm.history == ref["history"]["publish"][:t]
        for role, parts in zip(ROLES, zip(*samples, strict=True), strict=True):
            results[role].append(replay(*parts[0], parts[1:]))
        del saved, reference, detail, look, actual, samples
    # Keep the training graph's grad mode for the original validation readout.
    assert torch.is_grad_enabled()
    actual_score = arm.check(ids[a.steps :])
    expected_score = ref["checks"][-1]["validation"]["publish"]
    assert actual_score == expected_score, (actual_score, expected_score)
    data = {}
    for name, rows in results.items():
        series, split_data = zip(*rows, strict=True)
        data[name] = np.stack(series)
        data[name + "_split"] = np.stack(split_data)
    metadata = {
        "meta": meta,
        "steps": STEPS,
        "keys": KEYS,
        "stages": solve.STAGES,
        "source": sources(),
    }
    with (root / f"paths{a.seed}.npz").open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(metadata), **data)
    print("verified solver", a.seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=archive.SEEDS, default=archive.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.setup()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        owner = None
        for seed in args.seeds:
            if (args.out / f"paths{seed}.npz").exists():
                raise FileExistsError(seed)
            cfg, tokens, base, header = study.archive.inputs(1, seed)
            if owner is None:
                owner = study.make(cfg, tokens, base)
            run(owner, cfg, tokens, base, header, args.out)
