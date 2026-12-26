"""Select projection phases and the shared expert before compiling E32 updates."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from rtx.autotune.eden_projection import tune_direct_projection
from rtx.autotune.outcomes import TrialOutcome

from . import tune_situ_h128_front as front


def select(rows):
    # Keep the exact incumbent for changes below the 1.5% screen threshold.
    base = rows[0]
    candidates = [r for r in rows if not any(r["err"])]
    best = min(candidates, key=lambda r: median(r["ms"]))
    return (best if median(best["ms"]) <= 0.985 * median(base["ms"]) else base)["p"]


def mx_plans(phase, first=None):
    base = front.plans("mx", "out")[0]
    if phase == "forward":
        return [
            dict(base, idx=i, f=f)
            for i, f in (
                (1, "n2"),
                (1, "m2"),
                (1, "n1"),
                (1, "n4"),
                (1, "m4"),
                (0, "n2"),
                (0, "m2"),
                (0, "n1"),
            )
        ]
    return [
        dict(p, f=first["f"], forward_idx=first["idx"])
        for p in [*front.plans("mx", "out"), dict(base, dx="m4", dw="n2")]
    ]


def mx_phase(args, dy, phase, first=None):
    plans = mx_plans(phase, first)
    graphs = []
    for p in plans:
        for _ in range(3):
            y = front.operator("mx", "linear", p, args)(*args)
            torch.autograd.grad(y, args, dy)
        f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream()
        fn = front.operator("mx", "linear", p, args)
        with torch.cuda.graph(f, stream=stream):
            y = fn(*args)
        with torch.cuda.graph(b, stream=stream):
            g = torch.autograd.grad(y, args, dy)
        graphs.append((f, b, y, g))
    records = []
    for p, (f, b, y, g) in zip(plans, graphs, strict=True):
        torch.cuda.manual_seed(812)
        f.replay()
        b.replay()
        sample = ((y.detach(), *g), torch.cuda.get_rng_state())
        if not records:
            reference = sample
        err = front.errors(reference, sample)
        records.append({"p": p, "err": err, "ms": []})
    # Refresh every saved activation before measuring its backward graph.
    for i in range(10):
        events = []
        for idx in list(range(len(graphs)))[:: 1 - 2 * (i % 2)]:
            f, b, *_ = graphs[idx]
            f.replay()
            b.replay()
            for _ in range(16):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                if phase == "backward":
                    f.replay()
                start.record()
                (b if phase == "backward" else f).replay()
                end.record()
                events.append((idx, start, end))
        events[-1][-1].synchronize()
        for j, r in enumerate(records):
            r["ms"].append(sum(a.elapsed_time(b) for k, a, b in events if k == j) / 16)
    return records


def shared(m, mode):
    args, dy = front.inputs(m, 512, "shared", 8113)
    choices = front.plans(mode, "shared")
    plans = choices if mode == "mx" else [choices[i] for i in (0, 2, 3)]
    graphs = []
    records = []
    for p in plans:
        graph = front.build(mode, "shared", p, args, dy)
        sample = front.replay(graph, 22)
        if not graphs:
            reference = sample
        records.append({"p": p, "err": front.errors(reference, sample), "ms": []})
        graphs.append(graph)
    for i in range(10):
        for j, t in front.timed(
            graphs, list(range(len(graphs)))[:: 1 - 2 * (i % 2)], 16
        ):
            records[j]["ms"].append(t)
    return records


def export_trials(cache, output):
    records = {}
    for role in ("out", "qkv"):
        rows = []
        for journal in (cache / role, cache / role / "qualification"):
            for line in (journal / "observations.jsonl").read_text().splitlines():
                trial = json.loads(line)
                outcome = TrialOutcome.from_dict(trial["outcome"])
                (phase,) = [
                    k.split("=")[1]
                    for k in trial["features"]
                    if k.startswith("context.workload.phase=")
                ]
                rows.append(
                    {
                        "phase": phase,
                        "config": trial["config"],
                        "parent": trial["parent_config_id"],
                        "id": trial["config_id"],
                        "status": outcome.status,
                        "eligible": outcome.timing_eligible,
                        "ms": outcome.median_ms,
                        "elapsed_s": trial["elapsed_s"],
                    }
                )
        records[role] = rows
    output.write_text(json.dumps(records, allow_nan=False, indent=2) + "\n")


def run(m, cache, reverse):
    results = {}
    plans = {}
    for role in ("out", "qkv", "shared"):
        for mode in ("mx", "nv") if reverse else ("nv", "mx"):
            k = role + mode
            start = monotonic()
            print("start", m, k, flush=True)
            if role == "shared":
                rows = shared(m, mode)
                plans[k] = select(rows)
                results[k] = {"trials": rows}
            elif mode == "mx":
                args, dy = front.inputs(m, 512, role, 8113)
                f = mx_phase(args, dy, "forward")
                b = mx_phase(args, dy, "backward", select(f))
                plans[k] = select(b)
                results[k] = {"forward": f, "backward": b}
            else:
                args, _ = front.inputs(m, 512, role, 8113)

                def tune(args=args, role=role):
                    return tune_direct_projection(
                        *args,
                        prepack=False,
                        pipeline_search=True,
                        max_trials=16,
                        output_dir=cache / role,
                        progress=print,
                    )

                cold = tune()
                hot = tune()
                assert hot.config == cold.config and hot.evaluated_trials == 0
                assert cold.evaluated_trials == 16 and not cold.config.prepack
                p = asdict(cold.config)
                plans[k] = [p[i] for i in ("fwd", "dx", "dw", "parallel")]
                results[k] = {
                    "evidence": cold.tuning_evidence,
                    "trials": cold.evaluated_trials,
                    "reload": hot.evaluated_trials,
                }
            torch.cuda.synchronize()
            results[k]["seconds"] = monotonic() - start
            print(k, plans[k], results[k]["seconds"], flush=True)
    return {
        "tokens": m,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "selected": plans,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokens", type=int, choices=(4096, 8192))
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    cache = a.out.with_suffix(".search")
    cache.mkdir()
    front.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.tokens, cache, a.reverse)
    export_trials(cache, a.out.with_suffix(".trials.json"))
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
