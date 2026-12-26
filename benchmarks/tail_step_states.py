"""Capture paired pre-step Muon states by replaying archived NVFP4 trajectories."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_first_dw as first

h = first.h
job = h.job
study = h.study
STEPS = (500, 1500, 2800)


def source():
    return sha256(Path(__file__).read_bytes() + first.source().encode()).hexdigest()


def tensors(model, masters, opt):
    return list(job.replay.state_tensors(model, masters, opt))


def checksum(state):
    return job.digest([*state, torch.cuda.get_rng_state()])


def capture(dest, seed, ids):
    ref = first.policy.control(study.ROOT, "pre", seed)
    if job.board() != ref["board"]:
        raise ValueError("Use the matched board for each seed")
    dest = dest / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    info = dest / "manifest.json"
    if info.exists():
        if json.loads(info.read_text())["source"] != source():
            raise ValueError("Different replay source")
        return
    checks = {}
    state = []

    def optimizer(model, masters):
        opt = h.heads(model, masters)
        state.extend((model, masters, opt))
        return opt

    replay = job.replay.Replay

    class Save(replay):
        def __call__(self, t):
            step = self.count + ref["warm"]
            save = self.step.__name__ == "full" and step in STEPS
            if save:
                if not t.equal(ids[step]):
                    raise ValueError("Unexpected replay input")
                ts = tensors(*state)
                checks[step] = {"before": checksum(ts)}
                torch.save(
                    {
                        "state": [x.detach().cpu() for x in ts],
                        "rng": torch.cuda.get_rng_state(),
                    },
                    dest / f"{step}.pt",
                )
            results = super().__call__(t)
            if save:
                checks[step]["after"] = checksum(tensors(*state))
            return results

    with (
        study.recipe(),
        patch.object(job, "optimizer", optimizer),
        patch.object(job.replay, "Replay", Save),
    ):
        r = job.train(study.CONFIG, "pre", seed, ids)
    study.match(r, ref)
    if tuple(checks) != STEPS or any(
        r[k] != ref[k] for k in ("final", "rng", "source")
    ):
        raise ValueError("Replay mismatch")
    for a, b in zip(r["records"], ref["records"], strict=True):
        if any(v != b[k] for k, v in a.items() if k != "seconds"):
            raise ValueError(("Training changed", a["step"]))
    info.write_text(
        json.dumps(
            {"source": source(), "seed": seed, "final": r["final"], "checks": checks},
            indent=2,
        )
    )
    print("verified", seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = p.parse_args()
    study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for seed in study.SEEDS[args.shard :: 2]:
            capture(args.dest, seed, ids)
