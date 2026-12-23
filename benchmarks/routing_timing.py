"""Measure reliability of two timing protocols on the same validated routing graph."""

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from unittest.mock import patch


def prepare(root):
    from benchmarks.search_learning import ROUTE, load, write

    for s in load(root):
        if (
            s["family"] == ROUTE
            and s["effort"] == "thorough"
            and s["model"] in (71, 87, 69, 23, 79)
        ):
            write(
                root / f"timing{s['model']}.json",
                {
                    "model": s["model"],
                    "spec": s["spec"],
                    "tags": s["context"]["tags"],
                    "configs": [r["config"] for r in s["rows"][:4]],
                },
            )


def observe():
    pidlist = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
        ],
        text=True,
    )
    if any(x.strip() != str(os.getpid()) for x in pidlist.splitlines() if x.strip()):
        raise RuntimeError("competing GPU workload")
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,power.draw,clocks.sm,temperature.gpu,utilization.gpu",
            "--format=csv,noheader",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
        ],
        text=True,
    ).strip()


def run(path):
    from dataclasses import replace

    import torch

    from benchmarks import model_autotune as suite
    from rtx.autotune import measurement, routing

    payload = json.loads(path.read_text())
    report = {"env": observe(), "model": payload["model"], "cases": []}
    spec = suite.Model(**payload["spec"])
    seed = 19381
    torch.manual_seed(seed)
    policy = replace(suite.effort("balanced"), seed=seed)
    block = suite.Block(
        spec,
        mode="off",
        cache=path.parent / "cache",
        backend="mxfp8",
        policy=policy,
        device="cuda",
    )
    x = torch.randn(
        spec.tokens, spec.width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    scores = block.ffn.router.log_affinities(x)
    ev = routing.RoutingEvaluator(scores, payload["tags"], "train", policy)
    original = measurement.measure_cuda_batches
    queued = measurement.measure_graph_batches
    for i, cfg in enumerate(payload["configs"]):
        records = []

        def paired(graph, records=records, **options):
            # Capture once. Both protocols use identical GPU work and quality thresholds.
            steps = options["steps_per_replay"]
            baseline = dict(options)
            baseline.pop("steps_per_replay")
            baseline["calls_per_sample"] //= steps
            torch.cuda.synchronize()
            for j, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
                if j:
                    time.sleep(4)
                    from rtx.autotune.preparation_runtime import _warm_measurement_graph

                    _warm_measurement_graph(graph)
                    torch.cuda.synchronize()
                for arm in order:
                    start = time.perf_counter()
                    if arm == "A":
                        times, metadata = original(graph.replay, **baseline)
                        times = [t / steps for t in times]
                    else:
                        times, metadata = queued(graph, **options)
                    elapsed = time.perf_counter() - start
                    vals = times
                    good = measurement.runtime_timing_metadata(vals)["sampling"][
                        "collection"
                    ]["stationary"]
                    records.append(
                        {
                            "arm": arm,
                            "group": j,
                            "ms": statistics.median(vals),
                            "ok": good,
                            "wall_ms": 1000 * elapsed,
                            "retries": len(metadata.get("rejected_batches", [])),
                        }
                    )
                    if arm == "B":
                        result = times, metadata
            return result

        with patch.object(measurement, "measure_graph_batches", paired):
            o = ev.evaluate(routing.RoutingKernelConfig.from_dict(cfg))
        if not o.successful or len(records) != 32:
            raise RuntimeError(o.error or "expected paired graph timings")
        report["cases"].append(
            {
                "config": i,
                "backend": cfg["qb_backend"],
                "records": records,
                "max_error": o.max_abs_error,
                "env": observe(),
            }
        )
        path.with_suffix(".result.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            i,
            [(arm, sum(r["ok"] for r in records if r["arm"] == arm)) for arm in "AB"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare(args.path)
    else:
        import torch

        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.path)
