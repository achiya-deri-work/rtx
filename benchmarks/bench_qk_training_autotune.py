"""Benchmark the public Q/K prologue across two source trees on one CUDA device."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
from functools import wraps
import hashlib
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch


_SCRIPT = Path(__file__).resolve()
_ROOT = _SCRIPT.parents[1]
_FORMATS = ("dense", "mxfp8")
_STANDARD = (
    (512, 8, 32), (512, 16, 64), (512, 64, 128),
    (4096, 8, 32), (4096, 16, 64), (4096, 32, 128),
    (8192, 16, 32), (8192, 32, 64), (8192, 16, 128),
    (32768, 64, 32), (32768, 16, 64), (32768, 8, 128),
)


def _case(value):
    try:
        tokens, heads, dim = map(int, value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected tokens,heads,dim") from error
    if tokens < 1 or heads < 1 or dim not in (32, 64, 128):
        raise argparse.ArgumentTypeError("tokens and heads must be positive, dim must be 32, 64 or 128")
    return tokens, heads, dim


def _cases(args):
    if args.case:
        return args.case
    if args.suite == "smoke":
        return [(512, 8, 64)]
    if args.suite == "full":
        return list(itertools.product((512, 4096, 8192, 32768), (1, 4, 8, 16, 32, 64), (32, 64, 128)))
    return _STANDARD


def _read_jsonl(path):
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            records[tuple(row["case"])] = row
    return records


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _json_config(result):
    if is_dataclass(result):
        return asdict(result)
    if hasattr(result, "_asdict"):
        return result._asdict()
    if isinstance(result, tuple) and len(result) == 2:
        return {"rows": result[0], "warps": result[1]}
    return result


class _Selections:
    """Observe the actual selector calls while leaving launch selection intact."""

    def __init__(self, module):
        self.calls = []
        self.activity = []
        for name, event in (
            ("load_runtime_winner", "load"), ("save_runtime_winner", "save"), ("_tune", "search")
        ):
            original = getattr(module, name, None)
            if original is not None:
                setattr(module, name, self._observe(original, event))
        module.select_config = self._selector(module.select_config, "forward", 6)
        module.select_backward_config = self._selector(module.select_backward_config, "backward", 9)

    def _observe(self, original, event):
        @wraps(original)
        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            if event == "save":
                evidence = kwargs.get("tuning_evidence") or {}
                self.activity.append((event, {
                    "installed": result is not None,
                    "median_ms": kwargs.get("median_ms"),
                    "timing_fallback": bool(evidence.get("timing_fallback")),
                }))
            else:
                self.activity.append((event, result is not None))
            return result
        return record

    def _selector(self, original, phase, policy_position):
        @wraps(original)
        def record(*args, **kwargs):
            start = len(self.activity)
            result = original(*args, **kwargs)
            activity = self.activity[start:]
            policy = kwargs.get("policy", args[policy_position] if len(args) > policy_position else None)
            saved = [entry for event, entry in activity if event == "save"]
            if policy is False:
                source = "fixed"
            elif any(entry["timing_fallback"] for entry in saved):
                source = "timing_fallback"
            elif any(entry["installed"] for entry in saved):
                source = "first_hit_tuned"
            elif ("load", True) in activity:
                source = "disk_hit"
            elif ("search", True) in activity:
                source = "uncached_selection"
            else:
                source = "memory_hit"
            self.calls.append({"phase": phase, "config": _json_config(result), "source": source,
                               "log_gain_present": kwargs.get("log_gain") is not None,
                               "winner_write": saved[-1] if saved else None})
            return result
        return record

    def drain(self):
        calls = list(self.calls)
        self.calls.clear()
        self.activity.clear()
        return calls


def _inputs(tokens, heads, dim, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (tokens, heads, dim)
    q, k, dq, dk = (torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)
                    for _ in range(4))
    weights = torch.rand((2, 1, dim), device=device, generator=generator).add_(0.5)
    gain = torch.rand((heads, 1, 1), device=device, generator=generator).sub_(0.5)
    frequency = 10000 ** (-torch.arange(0, dim, 2, device=device).float() / dim)
    angles = torch.arange(tokens, device=device).float()[:, None] * frequency
    leaves = tuple(t.requires_grad_() for t in (q, k, weights, gain))
    return (*leaves, angles.sin(), angles.cos()), leaves, (dq, dk)


def _timed_host(call, device):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    output = call()
    torch.cuda.synchronize(device)
    return output, 1000.0 * (time.perf_counter() - start)


def _capture(call, warmup):
    for _ in range(warmup):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = call()
    return graph, outputs


def _time_graphs(graphs, samples, replays, warmup):
    for graph in graphs.values():
        for _ in range(warmup):
            graph.replay()
    torch.cuda.synchronize()
    durations = {name: [] for name in graphs}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    names = list(graphs)
    for index in range(samples):
        # Alternate the order of tuned and fixed graphs within each sample.
        for name in (names if index % 2 == 0 else names[::-1]):
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            end.record()
            end.synchronize()
            durations[name].append(start.elapsed_time(end) * 1000.0 / replays)
    return {
        name: {"median_us": statistics.median(series), "min_us": min(series),
               "max_us": max(series), "samples_us": series}
        for name, series in durations.items()
    }


def _sample(t):
    values = t.detach().flatten()
    indices = torch.arange(min(values.numel(), 33), device=t.device) * (values.numel() - 1)
    indices = indices // max(1, indices.numel() - 1)
    selected = values.index_select(0, indices).float()
    if not bool(selected.isfinite().all()):
        raise RuntimeError("the prologue produced a nonfinite sampled output or gradient")
    return selected.tolist()


def _signature(outputs, gradients, fmt):
    if fmt == "mxfp8":
        output_samples = [
            {"payload": _sample(t.qdata.view(torch.uint8)), "scales": _sample(t.scale.view(torch.uint8))}
            for t in outputs
        ]
    else:
        output_samples = [_sample(t) for t in outputs]
    return {"outputs": output_samples, "gradients": [_sample(t) for t in gradients]}


def _measure(case, args, device, op, policy, telemetry):
    tokens, heads, dim, fmt = case
    pair_bytes = 4 * tokens * heads * dim
    free, _ = torch.cuda.mem_get_info(device)
    # Multiple graph pools coexist only for a paired phase. Account for
    # static inputs, cotangents, captures, validation, and tuning workspace.
    estimate = int(pair_bytes * (8 if args.with_fixed else 5.5)) + 256 * 2**20
    if estimate > free * args.memory_fraction:
        return {"case": case, "status": "memory_budget", "estimated_peak_bytes": estimate, "free_bytes": free}
    torch.cuda.reset_peak_memory_stats(device)
    inputs, leaves, cotangents = _inputs(tokens, heads, dim, device, args.seed)

    def forward(selected_policy):
        return op(*inputs, output_format=fmt, backward_state="output", tuning_policy=selected_policy)

    def backward(outputs, retain_graph=False):
        # Both implementations accept the logical BF16 cotangents directly.
        # The MX handoff avoids a dense forward decode solely for the timer.
        return torch.autograd.grad(outputs, leaves, cotangents, retain_graph=retain_graph)

    hit = {}
    for stage in ("first", "cached"):
        outputs, fwd_ms = _timed_host(lambda: forward(policy), device)
        fwd_selection = telemetry.drain()
        gradients, bwd_ms = _timed_host(lambda: backward(outputs), device)
        hit[stage] = {"forward_ms": fwd_ms, "backward_ms": bwd_ms,
                      "forward_selection": fwd_selection, "backward_selection": telemetry.drain()}
        if stage == "cached":
            signature = _signature(outputs, gradients, fmt)
        del outputs, gradients

    schedules = {"tuned": policy}
    if args.with_fixed:
        schedules["fixed"] = False
    timings = {}
    graph_selections = {}
    for phase in ("forward", "backward", "training"):
        captured = {}
        graph_selections[phase] = {}
        for name, selected in schedules.items():
            if phase == "forward":
                call = lambda: forward(selected)
            elif phase == "backward":
                saved = forward(selected)
                call = lambda: backward(saved, retain_graph=True)
            else:
                call = lambda: backward(forward(selected))
            graph, results = _capture(call, args.warmup)
            captured[name] = (graph, (results, saved) if phase == "backward" else results)
            graph_selections[phase][name] = telemetry.drain()[-(4 if phase == "training" else 2):]
            del call, graph, results
            if phase == "backward":
                del saved
        timings[phase] = _time_graphs(
            {name: graph for name, (graph, _) in captured.items()}, args.samples, args.replays, args.warmup
        )
        for graph, _ in captured.values():
            graph.reset()
        del captured, graph, _
    return {"case": case, "status": "ok", "startup": hit, "steady": timings, "signature": signature,
            "graph_selections": graph_selections,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}


def _source_identity(root):
    files = ("rtx/qk_prologue.py", "rtx/autotune/qk_prologue.py", "rtx/kernels/qk_prologue.py",
             "rtx/formats/qk_mxfp8.py")
    return {file: hashlib.sha256((root / file).read_bytes()).hexdigest() for file in files}


def _worker(args):
    import importlib
    import rtx
    import triton

    root = args.source_root.resolve()
    if Path(rtx.__file__).resolve().parents[1] != root:
        raise RuntimeError(f"imported {rtx.__file__}, expected package under {root}")
    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires an available CUDA device")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    module = importlib.import_module("rtx.autotune.qk_prologue")
    policy = module.AutotunePolicy.preset("quick", max_trials=args.tune_trials, max_seconds=args.tune_seconds)
    telemetry = _Selections(module)
    manifest_path = args.output_dir / f"{args.worker}.manifest.json"
    manifest = {
        "arm": args.worker, "source_root": str(root), "source_hashes": _source_identity(root),
        "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(device), "capability": list(torch.cuda.get_device_capability(device)),
        "gpu_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        "python": sys.executable, "device": args.device, "seed": args.seed,
        "timing": {name: getattr(args, name) for name in ("warmup", "samples", "replays", "with_fixed")},
        "policy": json.loads(json.dumps(asdict(policy))),
        "runtime_cache": os.environ["RTX_AUTOTUNE_CACHE_DIR"],
        "triton_cache": os.environ["TRITON_CACHE_DIR"],
    }
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError(f"existing manifest at {manifest_path} differs from this worker")
    _write_json(manifest_path, manifest)
    path = args.output_dir / f"{args.worker}.jsonl"
    completed = _read_jsonl(path)
    stream = torch.cuda.Stream(device=device)
    for shape, fmt in itertools.product(_cases(args), args.format or _FORMATS):
        case = (*shape, fmt)
        if completed.get(case, {}).get("status") == "ok":
            continue
        print(f"{args.worker} {case} started", flush=True)
        with torch.cuda.stream(stream):
            row = _measure(case, args, device, rtx.qknorm_rope_scale, policy, telemetry)
        with path.open("a") as output:
            output.write(json.dumps(row) + "\n")
            output.flush()
            os.fsync(output.fileno())
        if row["status"] == "ok":
            us = row["steady"]["training"]["tuned"]["median_us"]
            sources = Counter(call["source"] for calls in ("forward_selection", "backward_selection")
                              for call in row["startup"]["first"][calls])
            print(f"{args.worker} {case} training {us:.2f} us {dict(sources)}", flush=True)
        else:
            print(f"{args.worker} {case} skipped by memory budget", flush=True)
        torch.cuda.empty_cache()


def _compare(root):
    old = _read_jsonl(root / "baseline.jsonl")
    new = _read_jsonl(root / "candidate.jsonl")
    if old and new:
        manifests = [json.loads((root / f"{arm}.manifest.json").read_text())
                     for arm in ("baseline", "candidate")]
        for key in ("gpu", "capability", "gpu_memory_bytes", "torch", "cuda", "triton", "seed", "timing"):
            if manifests[0][key] != manifests[1][key]:
                raise RuntimeError(f"cannot compare runs with different {key}: {manifests[0][key]} versus {manifests[1][key]}")
        for key in ("max_trials", "max_seconds"):
            if manifests[0]["policy"][key] != manifests[1]["policy"][key]:
                raise RuntimeError(f"cannot compare runs with different tuning policy {key}")
    rows = []
    for case in sorted(old.keys() & new.keys()):
        if any(arm[case]["status"] != "ok" for arm in (old, new)):
            continue
        phases = {}
        for phase in ("forward", "backward", "training"):
            baseline = old[case]["steady"][phase]["tuned"]["median_us"]
            candidate = new[case]["steady"][phase]["tuned"]["median_us"]
            phases[phase] = {"baseline_us": baseline, "candidate_us": candidate,
                             "speedup": baseline / candidate}
        rows.append({"case": case, "phases": phases,
                     "selection_sources": {label: _startup_sources(arm[case])
                                           for label, arm in (("baseline", old), ("candidate", new))},
                     "sampled_parity": _compare_samples(old[case]["signature"], new[case]["signature"])})
    _write_json(root / "comparison.json", rows)


def _startup_sources(row):
    return {stage: dict(Counter(call["source"]
                                for phase in ("forward_selection", "backward_selection")
                                for call in row["startup"][stage][phase]))
            for stage in ("first", "cached")}


def _compare_samples(baseline, candidate):
    def error(was, now):
        delta = [abs(x - y) for x, y in zip(was, now, strict=True)]
        scale_sq = max(sum(x * x for x in was), 1e-30)
        return {"max_abs": max(delta), "relative_l2": (sum(x * x for x in delta) / scale_sq) ** 0.5}

    outputs = []
    for was, now in zip(baseline["outputs"], candidate["outputs"], strict=True):
        if isinstance(was, dict):
            outputs.append({"payload_matches": was["payload"] == now["payload"],
                            "scales_match": was["scales"] == now["scales"]})
        else:
            outputs.append(error(was, now))
    gradients = [error(was, now)
                 for was, now in zip(baseline["gradients"], candidate["gradients"], strict=True)]
    return {"outputs": outputs, "gradients": dict(zip(("q", "k", "affine", "log_gain"), gradients))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("baseline", "candidate", "both"), default="both")
    parser.add_argument("--baseline-root", type=Path, help="Source tree from git archive 005bd1f rtx")
    parser.add_argument("--candidate-root", type=Path, default=_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=("smoke", "standard", "full"), default="standard")
    parser.add_argument("--case", type=_case, action="append", help="Override the suite with tokens,heads,dim")
    parser.add_argument("--format", choices=_FORMATS, action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--tune-trials", type=int, default=8)
    parser.add_argument("--tune-seconds", type=float, default=15.)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--replays", type=int, default=30)
    parser.add_argument("--with-fixed", action="store_true", help="Also alternate tuned and tuning-disabled graphs")
    parser.add_argument("--memory-fraction", type=float, default=0.8, help="Maximum estimated fraction of free VRAM")
    parser.add_argument("--worker", choices=("baseline", "candidate"), help=argparse.SUPPRESS)
    parser.add_argument("--source-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if min(args.warmup, args.samples, args.replays, args.tune_trials, args.tune_seconds) <= 0:
        parser.error("warmup, samples, replays, and tuning limits must be positive")
    if not 0 < args.memory_fraction <= 1:
        parser.error("memory-fraction must be in (0, 1]")
    if args.worker:
        _worker(args)
        return

    arms = ("baseline", "candidate") if args.arm == "both" else (args.arm,)
    roots = {"baseline": args.baseline_root, "candidate": args.candidate_root}
    for arm in arms:
        if roots[arm] is None or not (roots[arm] / "rtx" / "qk_prologue.py").is_file():
            parser.error(f"provide --{arm}-root with an RTX source tree")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    forwarded = sys.argv[1:]
    for arm in arms:
        source = roots[arm].resolve()
        environment = dict(os.environ, PYTHONPATH=str(source),
                           RTX_AUTOTUNE_CACHE_DIR=str(args.output_dir / arm / "rtx-cache"),
                           TRITON_CACHE_DIR=str(args.output_dir / arm / "triton-cache"))
        # Keep the launch working directory so any relative CLI paths remain valid.
        command = [sys.executable, str(_SCRIPT), *forwarded, "--worker", arm, "--source-root", str(source)]
        subprocess.run(command, env=environment, check=True)
    _compare(args.output_dir)


if __name__ == "__main__":
    main()
