"""Trace one P5 first hit and strict winner reload in separate processes.

Run with Python 3.12+, one idle GPU visible and a new output directory. Python monitoring
is confined to these workers. Artifact IDs are diagnostics, never cache keys.
"""

import argparse
import hashlib
import io
import os
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from . import tuning_regression as panel


def _targets():
    import triton
    from cutlass import cute
    from cutlass.base_dsl.compile_backend import CompilerBackend
    from cutlass.base_dsl.compiler import Compiler
    from cutlass.base_dsl.dsl import BaseDSL
    from torch._dynamo import convert_frame

    from rtx.autotune import (
        attention_plans,
        core,
        effort,
        measurement,
        paired_promotion,
    )
    from rtx.autotune.orchestrator import AutotuneOrchestrator
    from rtx.autotune.preparation_runtime import _warm_measurement_graph
    from rtx.autotune.sampling import mixed_pool
    from rtx.autotune.store import JsonlTuningStore
    from rtx.autotune.strategies import CoordinateLocalSearch

    return {
        "prepare": panel.suite.prepare,
        "attention": attention_plans.select,
        "attention_capture": attention_plans._capture,
        "attention_check": attention_plans._errors,
        "attention_compare": attention_plans.compare,
        "search_setup": effort.make_effort_autotuner,
        "candidate_pool": mixed_pool,
        "search": AutotuneOrchestrator._tune_locked,
        "journal_append": JsonlTuningStore._append,
        "local_proposal": CoordinateLocalSearch.propose,
        "candidate": core.evaluate_proposal,
        "finalists": paired_promotion.promote,
        "sample": measurement.measure_cuda_batches,
        "graph_warmup": _warm_measurement_graph,
        "dynamo": convert_frame._compile,
        "triton": triton.compile,
        "cute_compile": type(cute.compile).__call__,
        "cute_preprocess": BaseDSL._preprocess_and_replace_code,
        "cute_ir": BaseDSL.generate_original_ir,
        "cute_backend": CompilerBackend.compile,
        "cute_passes": Compiler.compile,
    }


def _cute_id(args):
    # Explicit cute.compile can bypass the file cache and omit module_hash.
    # Fingerprint actual compiler inputs, including the pass pipeline.
    buffer = io.BytesIO()
    args["module"].operation.write_bytecode(buffer)
    digest = hashlib.sha256(buffer.getbuffer())
    for name in ("pipeline", "arch"):
        digest.update(b"\0" + args[name].encode())
    return digest.hexdigest()


def _partition(spans):
    """Charge each nanosecond once, even when prepare waits on a worker."""
    events = []
    for i, (label, start, end) in enumerate(spans):
        if end < start:
            raise ValueError("negative span")
        if end > start:
            events.extend(((start, 1, i), (end, -1, i)))
    totals = Counter()
    active = {}
    previous = 0
    for stamp, change, i in sorted(events):
        # Innermost (most recently entered) live call owns the interval.
        if active:
            totals[active[next(reversed(active))]] += stamp - previous
        if change == 1:
            active[i] = spans[i][0]
        else:
            del active[i]
        previous = stamp
    return totals


def _factory_name(frame):
    """Find the requesting RTX code without retaining frames, paths or arguments."""
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module.startswith("rtx.") and module != "rtx.kernels._expert_cache":
            return f"{module}.{frame.f_code.co_qualname}"
        frame = frame.f_back
    return "unknown"


class Trace:
    """Thread-local nesting, shared wall timeline. No changes to traced code."""

    def __init__(self):
        self.stacks = defaultdict(list)
        self.spans = []
        self.builds = []
        self.cute_requests = []
        self.errors = []
        self.labels = {}
        self.total = 0
        self.running = False

    def start(self, code, offset):
        label = self.labels[code]
        if label == "prepare":
            self.running = True
        if not self.running:
            return
        start = time.perf_counter_ns()
        key = None
        if label == "cute_passes":
            key = _cute_id(sys._getframe(1).f_locals)
            stop = time.perf_counter_ns()
            self.spans.append(("fingerprint", start, stop))
            start = stop
        self.stacks[threading.get_ident()].append((code, start, key))

    def finish(self, code, offset, value):
        if not self.running:
            return
        end = time.perf_counter_ns()
        stack = self.stacks[threading.get_ident()]
        if not stack or stack[-1][0] is not code:
            # PY_RETURN is not emitted for an exceptional exit.
            self.errors.append(code.co_name)
            return
        _, start, key = stack.pop()
        label = self.labels[code]
        self.spans.append((label, start, end))
        if label == "prepare":
            self.running = False
            self.total = end - start
        if label == "cute_compile":
            # Inclusive wall time, including nested IR generation, fingerprint,
            # compiler passes and backend. Never add to the exclusive totals.
            self.cute_requests.append(
                {
                    "factory": _factory_name(sys._getframe(1).f_back),
                    "inclusive_ns": end - start,
                }
            )
        if label == "triton":
            args = sys._getframe(1).f_locals
            key = value.hash
            hit = not args["always_compile"] and args["metadata_path"] is not None
        elif label == "cute_passes":
            hit = False
        else:
            return
        self.builds.append(
            {"compiler": label, "identity": key, "hit": hit, "elapsed_ns": end - start}
        )

    @contextmanager
    def watch(self, functions):
        if not hasattr(sys, "monitoring"):
            raise RuntimeError(
                "Startup tracing requires Python 3.12+ with sys.monitoring"
            )
        m = sys.monitoring
        tool = m.PROFILER_ID
        self.labels = {fn.__code__: name for name, fn in functions.items()}
        m.use_tool_id(tool, "RTX first-hit trace")
        try:
            m.register_callback(tool, m.events.PY_START, self.start)
            m.register_callback(tool, m.events.PY_RETURN, self.finish)
            for code in self.labels:
                m.set_local_events(tool, code, m.events.PY_START | m.events.PY_RETURN)
            yield
        finally:
            for code in self.labels:
                m.set_local_events(tool, code, 0)
            m.register_callback(tool, m.events.PY_START, None)
            m.register_callback(tool, m.events.PY_RETURN, None)
            m.free_tool_id(tool)

    def report(self):
        calls = Counter(label for label, _, _ in self.spans)
        if any(self.stacks.values()) or self.errors or calls["prepare"] != 1:
            raise RuntimeError(f"incomplete startup trace: {self.errors[:3]}")
        exclusive = _partition(self.spans)
        if sum(exclusive.values()) != self.total:
            raise RuntimeError("inconsistent startup timing")
        built = [(b["compiler"], b["identity"]) for b in self.builds if not b["hit"]]
        return {
            "prepare_ns": self.total,
            "exclusive_ns": dict(exclusive),
            "calls": dict(calls),
            "builds": self.builds,
            "cute_requests": self.cute_requests,
            "build_count": len(built),
            "distinct_build_inputs": len(set(built)),
        }


def worker(root, case, effort, phase):
    import torch

    spec = panel.panel(0)[case]
    trace = Trace()
    if phase == "cold":
        with trace.watch(_targets()):
            panel.cold(case, spec, root, effort)
    else:
        before = panel.observe()
        record = panel.cold_record(case, spec, root, effort, panel.metadata())
        cache = root / effort / record["cache"]
        os.environ["RTX_AUTOTUNE_CACHE_DIR"] = str(cache)
        with torch.cuda.stream(torch.cuda.Stream()), trace.watch(_targets()):
            model, winners = panel.suite.warm(
                spec, cache, "mxfp8", panel.suite.effort(effort)
            )
        if model[-1].index != record["plan"]:
            raise RuntimeError("attention plan changed on reload")
    report = trace.report()
    if phase == "reload":
        report.update(
            before=before,
            after=panel.observe(),
            winners={k: v["id"] for k, v in winners.items()},
        )
    panel.write(root / f"{phase}.json", report)
    print(
        phase,
        round(trace.total / 1e9, 3),
        "s",
        report["build_count"],
        "builds",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", choices=panel.panel(0), default="dense512")
    parser.add_argument("--effort", choices=panel.EFFORTS, default="quick")
    parser.add_argument("--worker", choices=("cold", "reload"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.worker:
        worker(root, args.case, args.effort, args.worker)
        return
    root.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for var in (
        "TORCHINDUCTOR_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "RTX_MXFP8_CUTE_CACHE_DIR",
        "RTX_AUTOTUNE_CACHE_DIR",
    ):
        env[var] = str(root / var)
    for phase in ("cold", "reload"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.profile_tuning_startup",
                str(root),
                "--case",
                args.case,
                "--effort",
                args.effort,
                "--worker",
                phase,
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
