"""Interleave compiled, captured trained D512 inference from the same frozen checkpoint."""

import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

import rtx

from . import evaluate_trained_eden as ev
from .compare_situ_backward import ORDERS
from .qualify_inference_reuse import stats

exp = ev.exp
REPS = 16


def capture(model, ids, shape):
    x = exp.inputs(ids, shape).clone()
    changed = exp.inputs(ids, shape, 1)
    torch.compiler.reset()

    def compile_run():
        f = torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        return f, f(x)

    (fn, y), compile_s = exp.elapsed(compile_run)
    z = fn(changed)
    if y.equal(z) or not torch.isfinite(y).all():
        raise ValueError("Invalid inference")
    fn(x)
    eager = model(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn(x)
    for t, ref in [(changed, z), (exp.inputs(ids, shape), y)]:
        x.copy_(t)
        graph.replay()
        if not torch.equal(out, ref):
            raise ValueError("Changed input replay failed")
    rec = {
        "shape": shape,
        "compile_s": compile_s,
        "hash": exp.signature(out),
        "eager_equal": torch.equal(out, eager),
        "eager_relative_l2": float((out.float() - eager).norm() / eager.float().norm()),
    }
    if shape == exp.SHAPES[0]:
        rec["compiled_quality"] = ev.score(fn, ids[exp.snap.study.STEPS :])
    return (graph, x, out, fn), rec


def measure(graph, events):
    a, b = events
    a.record()
    for _ in range(REPS):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / REPS


def timed(graphs, reverse):
    cases = [(n, mode) for n in graphs for mode in graphs[n] if mode != "nv"]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    pairs = {(n, m): [] for n, m in cases}
    for g, order in enumerate(ORDERS):
        if g:
            time.sleep(4)
        for n, m in cases:
            measure(graphs[n][m][0], events)
        for slot, label in enumerate(order):
            pos = (g * 3 + slot) % len(cases)
            items = cases[pos:] + cases[:pos]
            if g in (1, 2):
                items.reverse()
            for n, m in items:
                arm = m if (label == "B") ^ reverse else "nv"
                us = measure(graphs[n][arm][0], events)
                pairs[n, m].append({"group": g, "arm": arm, "us": us})
    results = []
    for (n, m), rows in pairs.items():

        def obs(key, g=None, rows=rows):
            return [
                r["us"]
                for r in rows
                if r["arm"] == key and (g is None or r["group"] == g)
            ]

        factors = [median(obs(m, g)) / median(obs("nv", g)) for g in range(4)]
        result = {
            "tokens": n,
            "other": m,
            "nv_us": stats(obs("nv")),
            "other_us": stats(obs(m)),
            "groups": factors,
            "nv_speedup": median(factors),
            "samples": rows,
        }
        print("TIMED", n, m, round(result["nv_speedup"], 4), flush=True)
        results.append(result)
    return results


def run(a):
    reference = json.loads((a.out / f"quality{a.shard}.json").read_text())
    if reference["source"] != ev.source():
        raise ValueError("Changed quality source")
    with rtx.inference(cache_dir=a.cache, policy=exp.POLICY) as session:
        models, ids, doc = ev.setup(a, "base", session)
        if doc["meta"] != reference["runs"][0]["meta"]:
            raise ValueError("Changed checkpoint")
        captures = {}
        graphs = {}
        for shape in exp.SHAPES:
            n = shape[0] * shape[1]
            captures[n] = {}
            graphs[n] = {}
            for mode, model in models.items():
                graph, rec = capture(model, ids, shape)
                if n == 4096:
                    eager = reference["runs"][0]["stats"][mode]
                    if abs(eager["loss"] - rec["compiled_quality"]["loss"]) > 0.01:
                        raise ValueError("Diverging compiled readout")
                graphs[n][mode] = graph
                captures[n][mode] = rec
                print("CAPTURED", n, mode, rec["eager_relative_l2"], flush=True)
        timings = timed(graphs, bool(a.shard))
        for n, group in graphs.items():
            for mode, (graph, _, out, _) in group.items():
                graph.replay()
                if exp.signature(out) != captures[n][mode]["hash"]:
                    raise ValueError("Graph output changed after interleaving")
    if ev.cache_signature(a.cache) != reference["observations"]:
        raise ValueError("Unexpected extra tuning")
    doc.update(
        timings=timings,
        captures=captures,
        replays=REPS,
        orders=ORDERS,
        reverse=bool(a.shard),
        source=ev.source(),
        script=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with (a.out / f"timing{a.shard}.json").open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    with (
        exp.snap.saved.recipe(),
        torch.no_grad(),
        torch.cuda.stream(torch.cuda.Stream()),
        patch(
            "rtx.autotune.runtime.run_runtime_config_tuner",
            side_effect=AssertionError("Unexpected retune"),
        ),
    ):
        run(exp.arguments())
