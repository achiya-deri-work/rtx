"""Hold four NVFP4 trajectories fixed while changing the forward precision."""

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import torch

from . import tail_mixed_study as mixed
from .report_nvfp4_tail import write
from .report_tail_mixed import effect
from .tail_step_states import STEPS
from .tail_step_states import source as snapshot_source

study, job = mixed.study, mixed.job
CASES = ("pre", "gate", "v", "o", "vo", "both", "down", "common")
DEST = mixed.DEST / "readout"


def fingerprint():
    return sha256(Path(__file__).read_bytes() + mixed.source().encode()).hexdigest()


def ref(seed):
    return mixed.train.s.first.policy.control(study.ROOT, "pre", seed)


@torch.no_grad()
def measure(model, case, batches):
    study.common(model, case == "common")
    for block in model.layers:
        block.self_attn.qkv_proj.precision = "mx" if case == "v" else "nv"
        block.self_attn.out_proj.precision = "mx" if case == "o" else "nv"
        block.mlp.precision = "mx" if case == "down" else "nv"
    with mixed.policy(model, case) if case in mixed.CASES else nullcontext():
        return torch.stack([torch.stack(job.metrics(model, b)) for b in batches]).mean(
            0
        )


@torch.no_grad()
def run(states, seed, batches):
    dest = DEST / f"{seed}.json"
    if dest.exists():
        raise FileExistsError(dest)
    info = json.loads((states / str(seed) / "manifest.json").read_text())
    control = ref(seed)
    if (
        info["source"] != snapshot_source()
        or info["seed"] != seed
        or info["final"] != control["final"]
        or job.board() != control["board"]
        or job.digest([batches]) != control["heldout"]
    ):
        raise ValueError("Checkpoint or validation mismatch")
    model = study.build("pre", 16, seed).eval()
    params = list(model.parameters())
    rows = []
    for step in STEPS:
        data = torch.load(
            states / str(seed) / f"{step}.pt", map_location="cpu", weights_only=True
        )
        if (
            job.digest([*data["state"], data["rng"]])
            != info["checks"][str(step)]["before"]
        ):
            raise ValueError("State mismatch")
        torch._foreach_copy_(params, [v.cuda() for v in data["state"][: len(params)]])
        digest = job.digest(params)
        rng = torch.cuda.get_rng_state()
        for case in CASES:
            vals = measure(model, case, batches)
            if not vals.isfinite().all():
                raise ValueError("Nonfinite")
            loss, accuracy = vals.tolist()
            if case in ("pre", "common"):
                key = "native" if case == "pre" else case
                if control["records"][step // 100][key] != {
                    "loss": loss,
                    "accuracy": accuracy,
                }:
                    raise ValueError(("Readout mismatch", case, step, seed))
            rows.append(
                {"step": step, "case": case, "loss": loss, "accuracy": accuracy}
            )
        if not rng.equal(torch.cuda.get_rng_state()) or job.digest(params) != digest:
            raise ValueError("Weights or RNG changed")
        print("verified", seed, step, flush=True)
    with dest.open("x") as f:
        json.dump(
            {
                "seed": seed,
                "source": fingerprint(),
                "final": control["final"],
                "rows": rows,
            },
            f,
            allow_nan=False,
            indent=1,
        )


def report():
    by_key = {}
    for seed in study.SEEDS:
        data = json.loads((DEST / f"{seed}.json").read_text())
        if (
            data["seed"] != seed
            or data["source"] != fingerprint()
            or data["final"] != ref(seed)["final"]
        ):
            raise ValueError("Reference changed")
        for row in data["rows"]:
            by_key[seed, row["step"], row["case"]] = row
    out = []
    for step in STEPS:
        for metric in ("loss", "accuracy"):
            for name in (*CASES[1:], "vo_interaction", "gate_vo_interaction"):
                pos, neg = ("vo", "pre"), ("v", "o")
                if name == "gate_vo_interaction":
                    pos, neg = ("both", "pre"), ("gate", "vo")
                elif name != "vo_interaction":
                    pos, neg = (name,), ("pre",)
                values = [
                    sum(by_key[s, step, c][metric] for c in pos)
                    - sum(by_key[s, step, c][metric] for c in neg)
                    for s in study.SEEDS
                ]
                out.append({"step": step, **effect(name, metric, values)})
    write(DEST / "effects.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path, nargs="?")
    p.add_argument("--shard", type=int, choices=(0, 1))
    a = p.parse_args()
    if a.states is None and a.shard is None:
        report()
    elif a.states is None or a.shard is None:
        p.error("Specify both states and shard")
    else:
        study.tail_grid.setup()
        DEST.mkdir(exist_ok=True, parents=True)
        with torch.cuda.stream(torch.cuda.Stream()):
            ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
            for seed in study.SEEDS[a.shard :: 2]:
                run(a.states, seed, ids[study.CONFIG.steps :])
