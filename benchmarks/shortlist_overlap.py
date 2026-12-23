"""Compare isolated CPU compiler workers on the frozen P3 packed GEMM workload."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def worker(root, count, rank):
    if not 0 <= rank < count:
        raise ValueError("invalid worker rank")
    # Separate caches even when two workers encounter the same code.
    for name in (
        "CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "RTX_MXFP8_CUTE_CACHE_DIR",
    ):
        os.environ[name] = str(root / f"cache-{rank}" / name)
    import torch

    from rtx.autotune.compile_pipeline import compile_pipeline

    from .shortlist_runtime import PROBES, run

    prior = (
        Path(__file__).resolve().parents[1]
        / "autotune_priors/packed_gemm_5090_retrieval.json"
    )
    with compile_pipeline(root / "lease", "cuda") as lease:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("preflight cannot run during capture")
        for i in range(rank, len(PROBES), count):
            lease.event("start", index=i)
            run(root, prior, "retrieve", i, "cuda_graph")
            torch.cuda.synchronize()
            lease.event("finish", index=i, peak_bytes=torch.cuda.max_memory_allocated())


def analyze(events):
    owner = None
    starts, active, finished = {}, {}, {}
    wait = compile_s = overlap = gpu_s = 0.0
    calls = 0
    for e in sorted(events, key=lambda e: e["time"]):
        pid, now, kind = e["pid"], e["time"], e["event"]
        if kind == "gpu_acquired":
            if owner is not None or pid in active:
                raise ValueError("overlapping GPU leases")
            owner = pid
            began = now
            wait += e["wait_s"]
        elif kind == "gpu_released":
            if owner != pid:
                raise ValueError("release without lease")
            gpu_s += now - began
            owner = None
        elif kind == "compile_started":
            if pid == owner or pid in active or pid not in starts:
                raise ValueError("invalid compile interval")
            active[pid] = now
        elif kind == "compile_finished":
            start = active.pop(pid)
            if active:
                overlap += now - max(start, *active.values())
            compile_s += now - start
            calls += 1
        elif kind in ("start", "finish"):
            if owner != pid:
                raise ValueError("GPU work without lease")
            if kind == "start":
                if pid in starts or e["index"] in finished:
                    raise ValueError("duplicate probe")
                starts[pid] = now, e["index"]
            else:
                start, index = starts.pop(pid)
                if index != e["index"] or index in finished:
                    raise ValueError("incorrect probe completion")
                finished[index] = now - start
        else:
            raise ValueError(kind)
    if starts or active or owner is not None or not calls:
        raise ValueError("incomplete lease or no compiler events")
    return {
        "wait_s": wait,
        "compile_s": compile_s,
        "overlap_s": overlap,
        "lease_s": gpu_s,
        "compiles": calls,
        "shape_s": finished,
    }


def rss(pid):
    try:
        pages = Path(f"/proc/{pid}/statm").read_text().split()
        return int(pages[1]) * os.sysconf("SC_PAGE_SIZE") if pages else 0
    except (FileNotFoundError, ProcessLookupError):
        return 0


def benchmark(root, count):
    root.mkdir(parents=True, exist_ok=False)
    jobs = []
    peak = 0
    start = time.monotonic()
    try:
        for rank in range(count):
            with (root / f"worker-{rank}.log").open("w") as log:
                jobs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "benchmarks.shortlist_overlap",
                            str(root),
                            str(count),
                            "--rank",
                            str(rank),
                        ],
                        stdout=log,
                        stderr=log,
                    )
                )
        while any(j.poll() is None for j in jobs):
            if (
                any(j.poll() not in (None, 0) for j in jobs)
                or time.monotonic() - start > 180
            ):
                raise RuntimeError(f"worker failed or timed out, see {root}")
            peak = max(peak, sum(rss(j.pid) for j in jobs))
            time.sleep(0.025)
        if any(j.wait() for j in jobs):
            raise RuntimeError(f"worker failed, see {root}")
    finally:
        for j in jobs:
            if j.poll() is None:
                j.kill()
                j.wait()
    total = time.monotonic() - start
    events = [
        json.loads(line) for line in (root / "lease.jsonl").read_text().splitlines()
    ]
    metrics = analyze(events)
    if (
        set(metrics["shape_s"]) != set(range(8))
        or len({e["pid"] for e in events}) != count
    ):
        raise ValueError("incomplete worker coverage")
    results = []
    for i in range(8):
        path = root / f"retrieve-{i}"
        d = json.loads((path / "direct.json").read_text())
        (log,) = path.rglob("observations.jsonl")
        rows = [json.loads(line)["outcome"] for line in log.read_text().splitlines()]
        if (
            len(rows) != 4
            or any(r["status"] != "ok" for r in rows)
            or [a["strategy"] for a in d["attempts"]]
            != ["initial", "initial_neighborhood", "retrieval", "retrieval"]
        ):
            raise ValueError("unexpected trial sequence")
        results.append(
            {
                "index": i,
                "shape": d["shape"],
                "winner": d["winner"],
                "attempts": d["attempts"],
                "setup_s": d["seconds"],
                "checks": d["checks"],
                "unstable": sum(
                    not r["metadata"]["sampling"]["collection"]["stationary"]
                    for r in rows
                ),
            }
        )
    report = dict(
        workers=count,
        seconds=total,
        peak_rss=peak,
        env=d["env"],
        **metrics,
        needs_recheck=[r["index"] for r in results if r["unstable"]],
        results=results,
        events=events,
    )
    (root / "report.json").write_text(json.dumps(report, allow_nan=False))
    print(count, total, peak, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workers", type=int, choices=(1, 2))
    p.add_argument("--rank", type=int)
    args = p.parse_args()
    if args.rank is None:
        benchmark(args.root.resolve(), args.workers)
    else:
        worker(args.root.resolve(), args.workers, args.rank)
