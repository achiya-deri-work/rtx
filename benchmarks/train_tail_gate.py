"""Train a gate-scale policy against matched NVFP4 and MXFP8 per-head controls."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_tail_gate_gain as gain
from . import report_tail_precision as audit
from .report_nvfp4_tail import write
from .report_tail_head_muon import aggregate_effects
from .report_tail_split import group_means

probe = gain.probe
s, h, study, job = probe.s, probe.h, probe.study, probe.job
DEST = gain.screen.DEST / "training"
CASES = (*gain.screen.CASES[2:], *gain.PLANS)


def source():
    return sha256(Path(__file__).read_bytes() + gain.source().encode()).hexdigest()


def validate(r, ref, case):
    study.match(r, ref)
    for field in ("source", "rng", "name"):
        if r[field] != ref[field]:
            raise ValueError(("Changed control", field))
    if r["worker"] != source() or r["gate"] != case:
        raise ValueError("Wrong source or policy")
    if r["records"][0]["native"] == ref["records"][0]["native"]:
        raise ValueError("No initial change")
    if r["final"] in (ref["init"], ref["final"]) or [
        v["step"] for v in r["records"]
    ] != list(range(0, 3001, 100)):
        raise ValueError("Missing or inactive intervention")


def train(case, seed, ids):
    ref = s.first.policy.control(study.ROOT, "pre", seed)
    if job.board() != ref["board"]:
        raise ValueError("Use the matched GPU")
    dest = DEST / case / f"{seed}.json"
    if dest.exists():
        validate(json.loads(dest.read_text()), ref, case)
        return
    start = time.monotonic()
    with (
        study.recipe(),
        patch.object(job, "optimizer", h.heads),
        gain.policy(None, case),
    ):
        r = job.train(study.CONFIG, "pre", seed, ids)
    r.update(worker=source(), elapsed=time.monotonic() - start, gate=case)
    validate(r, ref, case)
    with dest.open("x") as f:
        f.write(json.dumps(r, allow_nan=False, indent=1) + "\n")


def report(case):
    dest = DEST / case
    scores = []
    effects = []
    limits = []
    for seed in study.SEEDS:
        nv = s.first.policy.control(study.ROOT, "pre", seed)
        mx = s.first.policy.control(study.ROOT, "mx", seed)
        study.match(mx, nv)
        candidate = json.loads((dest / f"{seed}.json").read_text())
        validate(candidate, nv, case)
        arms = {"mx": mx, "nv": nv, case: candidate}
        for name, r in arms.items():
            for v in r["records"][1:]:
                if not (
                    0 < v["grad_norm"] <= v["max_norm"]
                    and 0 <= v["clip_rate"] <= 1
                    and all(
                        0 < v[k]["loss"] < 100 and 0 <= v[k]["accuracy"] <= 1
                        for k in ("common", "native")
                    )
                ):
                    raise ValueError("Invalid scores or gradients")
            vals = audit.scores(r)
            for k in ("wall_s", "steady_tps"):
                del vals[k]
            scores.append({"seed": seed, "arm": name, **vals})
        for n in range(500, 3001, 100):
            data = {k: audit.window(r, n) for k, r in arms.items()}
            for key in data["nv"]:
                a, b, c = (data[k][key] for k in ("mx", "nv", case))
                effects.append(
                    {
                        "seed": seed,
                        "step": n,
                        "metric": key,
                        "change": c - b,
                        "nv_gap": b - a,
                        "candidate_gap": c - a,
                    }
                )
        vals = {r["arm"]: r for r in scores if r["seed"] == seed}
        limits.append(
            {
                k: vals[case][k] - vals["mx"][k]
                for k in ("native_loss", "native_accuracy")
            }
        )
    summary = list(group_means(scores, ["arm"], list(scores[0])[2:]))
    bounds = audit.bounds(limits, h.tail_margins.check(study.ROOT))
    for name, rows in (
        ("summary", summary),
        ("seeds", scores),
        ("bounds", [bounds]),
        ("effects", effects),
        ("means", list(aggregate_effects(effects))),
    ):
        write(dest / (name + ".csv"), rows)
    for r in summary:
        print(
            r["arm"],
            r["late_native_loss"],
            r["late_common_loss"],
            r["late_native_accuracy"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("--shard", type=int, choices=(0, 1))
    a = p.parse_args()
    if a.shard is None:
        report(a.case)
    else:
        study.tail_grid.setup()
        h.tail_margins.check(study.ROOT)
        (DEST / a.case).mkdir(exist_ok=True, parents=True)
        with torch.cuda.stream(torch.cuda.Stream()):
            ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
            for seed in study.SEEDS[a.shard :: 2]:
                train(a.case, seed, ids)
