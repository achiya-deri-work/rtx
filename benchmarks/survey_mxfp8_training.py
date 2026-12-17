"""Packed projected training survey. Run from the RTX root with PYTHONPATH=.:benchmarks."""
import argparse
import json
from pathlib import Path

import torch

import coverage_mxfp8_projected as coverage
import profile_mxfp8_projected as phases

IMAGE = (1941,) * 8 + (1461, 677) + (581,) * 6
LENGTHS = dict(coverage.LENGTHS, long=(4096,) * 8, extreme=(8192,) * 4,
               image=IMAGE, padded=IMAGE + (48,) * 15 + (0,),
               outlier=(4095,) + (513,) * 15)


def workload(name):
    mask, family, bucket = name.split("_")
    if mask not in ("c", "b") or family not in ("m64", "g64", "m128", "g128"):
        raise ValueError(name)
    lengths = LENGTHS[bucket]
    return coverage.Case(True, lengths, lengths, 8, 2 if family[0] == "g" else 8,
                         int(family[1:]), mask == "c")


def recipe(case, schedule):
    compact = "_compact" if case.hkv == 2 and case.d == 64 else ""
    return f"mx_square_decoded{compact}@{schedule}"


def trace(step, arm):
    for _ in range(5):
        values = step(arm)
    if not all(t.isfinite().all() for t in values.values()):
        raise RuntimeError("nonfinite capture")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = step(arm)
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    delta, _ = coverage.differences(outputs, values)
    if max(delta.values()) > .001:
        raise RuntimeError(delta)
    torch.cuda.cudart().cudaProfilerStart()
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    return delta


def run(args):
    case = workload(args.case)
    arm = recipe(case, args.schedule)
    if args.mode == "compare":
        result = coverage.run(args, case=case, arms=(recipe(case, args.control), arm))
    elif args.mode == "public":
        # Include each path's own prologue, gradient handling and projection.
        controls = ("bf16", "qk_only")
        live = []

        def guard():
            live.append(torch.cuda.memory_allocated())
            if torch.cuda.mem_get_info()[0] < 6144 * 2**20:
                raise RuntimeError("insufficient free memory")

        def paired(graphs, outputs):
            errors = {key: coverage.differences(outputs[arm], outputs[key]) for key in controls}
            torch.cuda.synchronize()
            for graph in graphs.values():
                for _ in range(5):
                    graph.replay()
            torch.cuda.synchronize()
            timing, pauses = coverage.time_pairs(graphs, arm, controls, guard)
            return dict(case=args.case, lengths=case.q_lengths, candidate=arm, results=timing,
                        errors=errors, live_bytes=live, pauses_s=pauses,
                        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))

        with torch.cuda.stream(torch.cuda.Stream()):
            result = coverage.measure(case, (*controls, arm), paired=paired)
    else:
        phases.WORKLOADS[args.case] = case
        phases.RECIPES[args.case] = arm
        with torch.cuda.stream(torch.cuda.Stream()):
            result = coverage.measure(case, (arm,), profile=lambda step: (
                trace(step, arm) if args.mode == "trace" else phases.profile(args.case, step)))
    return dict(result, causal=case.causal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "compare", "public", "trace"))
    parser.add_argument("case")
    parser.add_argument("--schedule", type=int, default=6)
    parser.add_argument("--control", type=int, default=6)
    parser.add_argument("--fa4-source", type=Path)
    args = parser.parse_args()
    if args.mode == "compare" and (args.schedule == args.control or not args.fa4_source):
        parser.error("comparison needs distinct schedules and --fa4-source")
    torch.cuda.set_per_process_memory_fraction(.20)
    print(json.dumps(run(args), allow_nan=False))
