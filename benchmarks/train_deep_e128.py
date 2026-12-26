"""Match data, then measured training time for two eight-block E128 encoders."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.experimental_parallel_qb import _shifted_affinity
from rtx.routing import BalancedRouter

from . import train_masked_e128 as job
from .masked_precision_tail import additional_holdout
from .parallel_qb import bounded_tie, build, hard, ref
from .train_parallel_qb import LATE, ROOT, Checked

POLICY = {**LATE["short_bins"], "steps": 1}
END = 1500
LIMIT = 2400


class GraphValidation:
    """Replay the warmed training forward and retain only detached metrics."""

    def __init__(self, pool):
        self.pool = pool
        self.graphs = {}

    def __call__(self, fn, held):
        if fn not in self.graphs:
            x = torch.empty_like(held[0])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                g, pool=self.pool, stream=torch.cuda.current_stream()
            ):
                loss, acc = fn(x)
                score = torch.stack((loss.detach(), acc.detach()))
                del loss, acc
            self.graphs[fn] = (g, x, score)
        g, x, score = self.graphs[fn]
        batches = []
        for batch in held:
            x.copy_(batch)
            g.replay()
            batches.append(score.clone())
        values = torch.stack(batches).mean(0).tolist()
        assert 0 < values[0] < float("inf") and 0 <= values[1] <= 1
        return values


def finish(a, mx, nv, rows):
    assert nv.cursor == mx.cursor == END and a.steps == LIMIT
    validation, window = additional_holdout(a)

    def read(arm):
        torch.cuda.set_rng_state(arm.rng)
        job.audit.check(arm)
        result = job.audit.measure(arm.fn, validation)
        assert torch.equal(arm.rng, torch.cuda.get_rng_state())
        return result

    left = read(mx)

    def endpoint():
        native = read(nv)
        common = job.common(nv, mx, validation, left)
        assert read(nv) == native
        print("validation", nv.cursor, left, native, common, flush=True)
        return {"step": nv.cursor, "nv": native, "nv_as_mx": common}

    equal_data = endpoint()
    times = {k: sum(r["wall_ms"] for r in rows if r["arm"] == k) * 93 for k in "AB"}
    tail = []
    spent = times["B"]
    # Stop just under the MXFP8 budget. Bound each new window, and retain
    # every update. Do not cherry-pick an earlier checkpoint after a miss.
    while nv.cursor < LIMIT:
        cost = spent / (nv.cursor - 12)
        count = min(93, LIMIT - nv.cursor, int((times["A"] - spent) / cost * 0.98) - 1)
        if count <= 0:
            break
        start = time.perf_counter()
        gpu = nv.advance(count)
        elapsed = 1000 * (time.perf_counter() - start)
        spent += elapsed
        job.audit.check(nv)
        tail.append(
            {
                "step": nv.cursor,
                "count": count,
                "wall_ms": elapsed,
                "gpu_ms_per_step": gpu,
            }
        )
    equal_clock = endpoint()
    assert mx.cursor == END and nv.cursor > END
    assert torch.isfinite(torch.tensor(nv.history)).all()
    print("clock", times, spent, flush=True)
    return {
        "depth": 8,
        "extra": window,
        "mx_wide": left,
        "equal_data": equal_data,
        "equal_clock": equal_clock,
        "tail": tail,
        "paired_ms": times,
        "nv_total_ms": spent,
        "clock_fraction": spent / times["A"],
        "consumed": job.job.digest(nv.ids[: nv.cursor].split(64)),
        "capacity_steps": a.steps,
    }


def run(board, seed, *, graph_validation=True):
    opt = job.OPTS[board]
    anchor = json.loads((ROOT / f"{opt}{seed}.json").read_bytes())
    assert anchor["steps"] == END
    calls = 0

    def factory(scores, k, qb, rounds, *args, **kw):
        nonlocal calls
        assert scores.shape == (32768, 128) and (k, qb, rounds) == (4, 5, 64)
        assert kw.get("stages") is None
        calls += 1
        return Checked(build(scores, 4, **POLICY), 4)

    pool = torch.cuda.graph_pool_handle()
    validation = (
        patch.object(job.audit, "measure", GraphValidation(pool))
        if graph_validation
        else nullcontext()
    )
    with (
        patch.object(job.job.Replay, "pool", pool),
        validation,
        patch.object(hard, "HardRoutingPlan", factory),
        patch.object(ref, "_deterministic_tie_break", bounded_tie),
        patch.object(BalancedRouter, "log_affinities", _shifted_affinity),
    ):
        result = job.run(opt, seed, 93, depth=8, extra_steps=LIMIT - END, finish=finish)
    for field in ("data", "device", "torch", "validation", "seed", "opt"):
        assert result[field] == anchor[field], field
    assert result["task"] == dict(
        anchor["task"], train_bytes=result["task"]["train_bytes"]
    )
    assert calls >= 16 and result["params"] > 330_000_000
    result["recipe"].update(
        qb=8192,
        repair=8192,
        price=POLICY,
        pools=4,
        bias_offset=-2.0,
        sinkhorn_steps=5,
        depth=8,
    )
    result["plan_calls"] = calls
    result["shared_pool"] = True
    result["graph_validation"] = graph_validation
    for file in (
        __file__,
        "benchmarks/parallel_qb.py",
        "benchmarks/muon_projection_replay.py",
        "benchmarks/situ_muon_symmetric.py",
        "benchmarks/train_situ_packed_restart.py",
        "rtx/experimental_parallel_qb.py",
        "benchmarks/masked_precision_tail.py",
    ):
        p = Path(file).resolve().relative_to(Path.cwd())
        result["sources"][str(p)] = job.control.signature(p)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("seed", type=int, choices=(741, 742, 743))
    p.add_argument("out", type=Path)
    p.add_argument("--uncaptured-validation", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    job.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        out = run(a.board, a.seed, graph_validation=not a.uncaptured_validation)
    with a.out.open("x") as f:
        json.dump(out, f, allow_nan=False)
