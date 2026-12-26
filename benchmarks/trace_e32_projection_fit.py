"""Replay two-choice dY on the exact E32 states used to diagnose V and O."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import e32_projection_fit as fit
from . import report_masked_e32_gradients as archive
from . import trace_masked_e32_gradients as probe

study = probe.study


def replay(base, trial, a, ids, ref, meta, doc):
    original, fields, info = archive.read(archive.ROOT, a.opt, a.seed)
    assert meta == info["meta"] == doc["meta"]
    study.reset(base, a, ids, ref)
    study.reset(trial, a, ids, ref)
    records = []
    logs = []
    for i, step in enumerate(archive.STEPS):
        while base.cursor < step - 1:
            base.advance(min(93, step - 1 - base.cursor))
        assert base.history == doc["history"]["nv"][: step - 1]
        saved = [v.detach().clone() for v in study.state(base)]
        rng = base.rng.clone()
        for arm, key in ((base, "all"), (trial, "nv"), (base, "nv")):
            study.restore(arm, saved, step - 1, rng)
            study.select(arm, key)
            arm.advance(1)
            result = probe.measure(arm, saved)
            if key == "all":
                assert arm.history[-1] == info["logs"][i]["all"]
                target = result
                assignments = probe.verify_routes(arm)
                next_rng = arm.rng.clone()
                continue
            study.job.equal(assignments, study.routes(arm))
            assert torch.equal(next_rng, arm.rng)
            assert arm.history[-1][:2] == info["logs"][i]["nv"][:2]
            stats = (
                torch.stack([probe.stats(target[f], result[f]) for f in fields])
                .cpu()
                .numpy()
            )
            if arm is trial:
                if i == 0:
                    assert arm.history[-1] == doc["history"]["dy"][0]
                assert np.isfinite(stats).all()
                logs.append(arm.history[-1])
                records.append(stats)
            else:
                np.testing.assert_array_equal(stats, original[i, 0].astype(stats.dtype))
                assert arm.history[-1] == info["logs"][i]["nv"]
                np.testing.assert_array_equal(stats[..., 0], records[-1][..., 0])
        del target, result, saved
    assert base.history == doc["history"]["nv"]
    assert base.check(ids[a.steps :]) == ref["checks"][-1]["validation"]["publish"]
    return np.stack(records), {
        "logs": logs,
        "fields": fields,
        "steps": archive.STEPS,
        "meta": meta,
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    probe.__file__,
                    fit.__file__,
                    study.__file__,
                    fit.situ_angle.__file__,
                ),
            )
        },
    }


def main(board, root, seeds):
    base = trial = None
    for seed in seeds:
        a, ids, ref, meta = study.archive.inputs(board, seed)
        path = root / f"dy_{a.opt}{seed}.npz"
        if path.exists():
            raise FileExistsError(path)
        doc = json.loads((root / f"stack_{a.opt}{seed}.json").read_bytes())
        if base is None:
            base = study.make(a, ids, ref)
            # Make verifies its warmup against the matching training run.
            with fit.specialize("dy") as counts:
                trial = study.make(
                    a, ids, dict(ref, history={"publish": doc["history"]["dy"]})
                )
            assert counts["dy"] > 0
        data, metadata = replay(base, trial, a, ids, ref, meta, doc)
        with path.open("xb") as f:
            np.savez_compressed(
                f, data=data, metadata=json.dumps(metadata, allow_nan=False)
            )
        print("checked", a.opt, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", default=archive.SEEDS, choices=archive.SEEDS
    )
    args = p.parse_args()
    study.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args.board, args.root, args.seeds)
