"""Prepare the small seed-841 corpus or report matched laptop training runs."""

import argparse
import csv
import gzip
import json
import statistics
from pathlib import Path

import numpy as np


def prepare(source, output):
    """Preserve the exact window order after shortening both sampling pools."""
    from benchmarks.train_moe_precision import windows
    from benchmarks.train_sparse_mlm import TOKENS

    data = np.load(source, mmap_mode="r")
    if data.dtype != np.uint16 or data.ndim != 1:
        raise ValueError("Expected flat uint16 FineWeb data")
    starts = windows(data, 256, 32, 841, tokens=TOKENS)
    boundary = 256 * TOKENS + 1
    reduced = np.full(boundary + 2_000_000, 256, dtype=np.uint16)
    for offsets, begin, stop, seed in (
        (starts[0], 0, boundary, 841),
        (starts[1], boundary, len(reduced), 524),
    ):
        order = np.random.default_rng(seed).permutation((stop - begin) // TOKENS)
        for old, index in zip(offsets, order[: len(offsets)], strict=True):
            new = begin + index * TOKENS
            reduced[new : new + TOKENS] = data[old : old + TOKENS]
    selected = windows(reduced, 256, 32, 841, tokens=TOKENS)
    for old, new in zip(starts, selected, strict=True):
        for a, b in zip(old, new, strict=True):
            np.testing.assert_array_equal(data[a : a + TOKENS], reduced[b : b + TOKENS])
    with output.open("xb") as stream:
        np.save(stream, reduced)


def read(path):
    root = path / "swiglu"

    def load(name):
        return json.loads((root / f"{name}.json").read_text())

    cfg, startup, done = map(load, ("config", "startup", "done"))
    rows = [
        json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()
    ]
    if not (
        (path / "exit").read_text().strip() == "0"
        and cfg["arm"] == "swiglu"
        and cfg["attention"] in ("bf16", "mxfp8")
        and (cfg["execution"], cfg["expert_moments"])
        in (("compact", "bf16"), ("wide", "fp32"))
        and cfg["parameters"] == 302625040
        and cfg["tokens"] == 7680
        and cfg["forward"] == "nvfp4"
        and cfg["backward"] == "mxfp8"
        and cfg["steps"] == done["steps"] == rows[-1]["step"] == 256
        and rows[-1]["stream"] == done["stream"]
        and rows[-1]["val/bits"] == done["bits"]
    ):
        raise ValueError(f"Invalid run {path}")
    samples = [row for row in rows if "speed/tok_s" in row and row["step"] > 64]
    if (
        [r["step"] for r in samples] != list(range(80, 257, 16))
        or [r["step"] for r in rows if "stream" in r] != [0, 128, 256]
        or not all(
            np.isfinite(r["train/grad_norm"]) and np.isfinite(r["train/loss"])
            for r in rows
            if "train/grad_norm" in r
        )
    ):
        raise ValueError(f"Incomplete or nonfinite training metrics in {path}")
    times = [r["speed/step_ms"] for r in samples]
    with (path / "gpu.csv").open() as f:
        gpu = [
            r
            for r in csv.reader(f, skipinitialspace=True)
            if len(r) == 7 and r[2].isdigit()
        ]
    summary = {
        "k_tokens_s": statistics.median(r["speed/tok_s"] for r in samples) / 1000,
        "window_step_ms_p50_p95_p99": np.percentile(times, [50, 95, 99]).tolist(),
        "peak_allocated_gib": max(startup["peak_allocated"], done["peak_allocated"])
        / 2**30,
        "peak_reserved_gib": max(startup["peak_reserved"], done["peak_reserved"])
        / 2**30,
        "cuda_free_after_capture_mib": startup["free"] / 2**20,
        "min_free_mib": min(int(r[2]) for r in gpu),
        "peak_temp_c": max(float(r[4]) for r in gpu if r[4].replace(".", "").isdigit()),
        "validation_bits": done["bits"],
    }
    return {
        "config": cfg,
        "startup": startup,
        "done": done,
        "summary": summary,
        "metrics": rows,
        "gpu": gpu,
    }


def report(path, output):
    result = {}
    common = None
    for directory in sorted(path.glob("*/*/swiglu/done.json")):
        run = read(directory.parents[1])
        cfg = run["config"]
        shared = {
            k: v
            for k, v in cfg.items()
            if k
            not in (
                "gpu",
                "source",
                "device",
                "attention",
                "execution",
                "expert_moments",
            )
        }
        signature = (
            shared,
            [(r["step"], r["stream"]) for r in run["metrics"] if "stream" in r],
        )
        if common is not None and common != signature:
            raise ValueError(f"Unmatched initialization or data stream in {directory}")
        common = signature
        key = directory.parents[1].relative_to(path).as_posix()
        result[key] = run
        print(key, run["summary"])
    if not result:
        raise ValueError("Expected device/run/swiglu directories")
    output.write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "report"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else report)(args.input, args.output)
