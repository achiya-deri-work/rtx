"""Compare complete 16-layer MXFP8 and NVFP4 training updates after warmup."""

import argparse
import importlib.util
import json
import sys
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import profile_tail_updates as base
from . import tail_margins
from . import tail_precision as study
from .train_nvfp4_tail import digest


def fingerprint():
    return sha256(
        Path(__file__).read_bytes()
        + Path(base.__file__).read_bytes()
        + study.source().encode()
    ).hexdigest()


def phases(r):
    """Capture events around the same update and check the replay after 18 steps."""
    names = (
        "start",
        "forward",
        "backward",
        "master_grads",
        "clip",
        "muon",
        "adam",
        "refresh",
    )
    marks = {n: torch.cuda.Event(enable_timing=True, external=True) for n in names}

    def mark(name):
        marks[name].record()

    params = list(r.model.parameters())
    buf = torch.empty_like(r.ids[0])

    def full():
        mark("start")
        r.model.zero_grad(set_to_none=True)
        loss, acc = study.job.metrics(r.model, buf)
        mark("forward")
        loss.backward()
        mark("backward")
        for p, w in zip(params, r.masters, strict=True):
            w.grad = p.grad.float()
        mark("master_grads")
        norm = torch.nn.utils.clip_grad_norm_(r.masters, 1.0, foreach=True)
        mark("clip")
        r.opt.step()
        mark("adam")
        with torch.no_grad():
            torch._foreach_copy_(params, r.masters)
        mark("refresh")
        return loss.detach(), acc, norm

    adam = r.opt.adam.step

    def split():
        mark("muon")
        return adam()

    observations = []
    pos = r.position
    snapshot = [t.detach().clone() for t in r.tensors]
    torch.cuda.set_rng_state(r.rng)
    ref = [torch.stack(r.runner(r.ids[pos + i])) for i in range(18)]
    state = digest(r.tensors)
    rng = torch.cuda.get_rng_state()
    with torch.no_grad():
        torch._foreach_copy_(r.tensors, snapshot)
    torch.cuda.set_rng_state(r.rng)
    graph = torch.cuda.CUDAGraph()
    with (
        patch.object(r.opt.adam, "step", split),
        torch.cuda.graph(graph, stream=torch.cuda.current_stream()),
    ):
        rec = full()
    for i, scores in enumerate(ref):
        buf.copy_(r.ids[pos + i])
        graph.replay()
        marks["refresh"].synchronize()
        if not torch.stack(rec).equal(scores):
            raise ValueError("Instrumented metrics diverged")
        if i >= 2:
            observations.append(
                {
                    end: marks[start].elapsed_time(marks[end])
                    for start, end in pairwise(names)
                }
            )
    if digest(r.tensors) != state or not rng.equal(torch.cuda.get_rng_state()):
        raise ValueError("Instrumentation changed the optimizer or RNG")
    return {
        "samples": observations,
        "state518": state,
        "median": {k: median(t[k] for t in observations) for k in names[1:]},
    }


def run(args):
    tail_margins.check(args.root)
    ids = study.job.eden_matrix.make_ids(study.CONFIG, study.job.TOKENS, False)
    arms = ("mx", args.arm) if args.seed % 2 else (args.arm, "mx")
    refs = [study.read(args.root, n, args.seed) for n in arms]
    study.match(*refs)
    spec = importlib.util.spec_from_file_location("paired_bench", args.helper)
    paired = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paired)
    runners = {
        k: base.Runner(args.root, n, args.seed, ids)
        for k, n in zip(("A", "B"), arms, strict=True)
    }
    previous = None

    def prepare(k):
        nonlocal previous
        if previous is not None:
            previous.rng = torch.cuda.get_rng_state()
        previous = runners[k]
        torch.cuda.set_rng_state(previous.rng)

    meta = {
        "command": sys.argv,
        "source": fingerprint(),
        "board": study.job.board(),
        "seed": args.seed,
        "helper": sha256(args.helper.read_bytes()).hexdigest(),
        "reference": {r.name: r.identity for r in runners.values()},
        "A": arms[0],
        "B": arms[1],
        "boundary": "updates 401-496 with training metrics, optimizer and refresh. GPU-resident tokens.",
    }
    rec = paired.measure(
        runners["A"].update,
        runners["B"].update,
        metadata=meta,
        gap=4,
        warmup=0,
        repeats=6,
        prepare=prepare,
        observe=base.observe,
    )
    previous.rng = torch.cuda.get_rng_state()
    for r in runners.values():
        if r.position != 496:
            raise ValueError("Missing updates")
        torch.cuda.set_rng_state(r.rng)
        for _ in range(4):
            r.update()
        r.rng = torch.cuda.get_rng_state()
        r.verify()
        rec[r.name] = {"state500": digest(r.tensors), "phases": phases(r)}
        print(r.name, rec[r.name]["phases"]["median"], flush=True)
    print(rec["summary"], flush=True)
    with (args.root / f"paired-{args.arm}-{args.seed}.json").open("x") as f:
        json.dump(rec, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=study.SEEDS, required=True)
    p.add_argument("--arm", choices=tuple(study.ARMS)[1:], default="pre")
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    a = p.parse_args()
    study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), study.recipe():
        run(a)
