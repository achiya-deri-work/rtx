"""Freeze a verified RTX layer search before compiling both training graphs."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import sustain_tail_situ_norm as sustained
from . import tail_fast_lt as lt
from . import tune_tail_thorough as tuning

space, study, perf = tuning.space, tuning.study, tuning.perf


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def winner(record, anchor, mode, role):
    """Rebuild the two search rounds and selection from raw timings."""
    rows = record["rows"]
    first = space.propose(anchor, mode, role, 24)

    def ranked(batch):
        return sorted(
            (i for i, r in enumerate(batch) if i and "ratio" in r),
            key=lambda i: -batch[i]["ratio"],
        )

    expected = list(first)
    if role != "rope":
        expected += space.propose(
            anchor,
            mode,
            role,
            tuning.POLICY.max_trials - len(first),
            first,
            [first[i] for i in ranked(rows[: len(first)])[:4]],
        )
    ids = [0, *ranked(rows)[:3]]
    if (
        [r["plan"] for r in rows] != expected
        or ids != record["finalists"]
        or len(ids) != 4
        or len(record["confirmation"]) != 8
    ):
        raise ValueError("Incomplete search")

    def ratio(group, j):
        if not all(isfinite(t) and t > 0 for _, t in group):
            raise ValueError("Invalid timing")
        return median(t for v, t in group if v == 0) / median(
            t for v, t in group if v == j
        )

    outputs = {"rope": 5, "qkv": 4, "out": 3, "situ": 5}[role]
    for r in rows:
        if "reject" in r and "ratio" not in r:
            continue
        if (
            len(r["errors"]) != outputs
            or not all(0 <= e <= 0.005 for e in r["errors"])
            or [i for i, _ in r["samples"]] != [0, 1, 1, 0, 1, 0, 0, 1]
            or ratio(r["samples"], 1) != r["ratio"]
        ):
            raise ValueError("Failed screen")
    choice, best = 0, 1.0
    for j, i in enumerate(ids):
        if len(rows[i]["fresh_errors"]) != outputs:
            raise ValueError("Missing fresh numerical check")
        ratios = [ratio(g, j) for g in record["confirmation"]]
        if ratios != rows[i]["confirmed"] or any(
            sorted(v for v, _ in g) != [0, 0, 1, 1, 2, 2, 3, 3]
            for g in record["confirmation"]
        ):
            raise ValueError("Invalid confirmation")
        gain = median(ratios)
        if (
            gain > max(best, 1.005)
            and sum(v > 1 for v in ratios) >= 6
            and all(0 <= e <= 0.005 for e in rows[i]["fresh_errors"])
        ):
            choice, best = i, gain
    if choice != record["choice"]:
        raise ValueError("Invalid winner")
    return rows[choice]["plan"]


def load(reference, trials):
    ref = study.full.report.read(reference)
    plans = {"nv": {}, "mx": {}}
    hashes = {}
    for mode, role in tuning.ROLES:
        path = trials / f"{mode}-{role}.json"
        rec = json.loads(path.read_text())
        if rec["identity"] != {
            "source": tuning.source(),
            "reference": digest(reference),
            "board": ref["board"],
            "torch": str(torch.__version__),
            "mode": mode,
            "role": role,
        }:
            raise ValueError(("Stale tuning record", path))
        p = winner(rec, space.base(ref, mode, role), mode, role)
        (plans if mode == "shared" else plans[mode])[role] = p
        hashes[path.name] = digest(path)
    return ref, plans, hashes


@contextmanager
def deploy(plans):
    original = perf.layers.apply

    class Block(study.Block):
        def __init__(self, block, norm, core):
            super().__init__(block, norm, partial(core, rows=plans["rope"]["backward"]))

    def install(model, mode, tokens, tune):
        def frozen(mm, role, width):
            return (space.spec(plans[mm][role], mm, role),)

        with patch.object(perf.layers, "plans", frozen):
            record = original(model, mode, tokens, False)
        if mode == "nv":
            schedule = space.nv_plan(plans[mode]["situ"], model.layers[0].mlp.schedule)
            for layer in model.layers:
                layer.mlp.schedule = schedule
            record["situ"]["plan"] = asdict(schedule)
        else:
            for layer in model.layers:
                out = layer.self_attn.out_proj
                out.f, out.b = space.mx_linear(
                    plans[mode]["out"], tokens, *out.weight.shape
                )
        return record

    with (
        space.dispatch(plans),
        patch.object(perf.layers, "CommonBlock", Block),
        patch.object(study, "Block", Block),
        patch.object(perf.layers, "apply", install),
    ):
        yield


def run(reference, trials, dest, *, control=None, long=False):
    if dest.exists():
        raise FileExistsError(dest)
    ref, plans, hashes = load(reference, trials)
    cfg = ref["setup"]
    if ref["board"] != perf.job.board():
        raise ValueError("Different board")
    solver = None
    if control:
        prior = json.loads(control.read_text())
        if (
            cfg["optimizer"] != "muon"
            or prior["trials"] != hashes
            or prior["solver"]
            or prior["harness"] != digest(Path(__file__))
            or prior["steps"] != perf.STEPS
            or prior["control"] != digest(reference)
            or long
        ):
            raise ValueError("Expected a matched short Muon control")
        solver = lt.DenseSolver()
        group = torch.optim.Muon([torch.zeros(1, 1, device="cuda")]).param_groups[0]
        for shape in lt.geometry(perf.layers.Layout(**cfg["layout"])):
            solver.prepare(shape, group)
    with (
        TemporaryDirectory() as tmp,
        deploy(plans),
        patch.object(perf.fast, "orthogonalize", solver) if solver else nullcontext(),
    ):
        out = Path(tmp) / "result.json"
        (sustained if long else study.full).run(reference, out)
        row = json.loads(out.read_text())
    for mode, r in row["models"].items():
        for role in space.ROLES:
            spec = space.spec(plans[mode][role], mode, role)
            if r["plans"][role]["specs"] != json.loads(json.dumps([spec])):
                raise ValueError("Layer plan not installed")
        if solver and any(
            r[k] != prior["models"][mode][k] for k in ("init", "rng", "scores", "end")
        ):
            raise ValueError(("Changed optimizer trajectory", mode))
    row["setup"].update(
        dest=str(dest),
        qkv="recompute_in_dw_pack",
        situ="prenorm",
        frozen_search="thorough",
    )
    row.update(
        trials=hashes,
        frozen=plans,
        search=tuning.source(),
        harness=digest(Path(__file__)),
        solver=list(solver.meta.values()) if solver else [],
        solver_reference=digest(control) if solver else None,
        solver_sources=[
            digest(Path(lt.__file__)),
            digest(Path(lt.__file__).with_name("sparse_muon_lt.py")),
        ],
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(row, f, indent=1, allow_nan=False)
    print("PASS", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trials", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--solver-control", type=Path)
    parser.add_argument("--sustained", action="store_true")
    args = parser.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(
            args.reference,
            args.trials,
            args.dest,
            control=args.solver_control,
            long=args.sustained,
        )
