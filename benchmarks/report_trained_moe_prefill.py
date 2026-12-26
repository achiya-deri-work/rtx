"""Audit replay order and recompute paired timing statistics for trained MoE prefill."""

import json
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from math import isfinite
from statistics import median

from . import trained_moe_prefill as study
from .report_nvfp4_tail import write

TOKENS = (128, 512, 8192)

# These E32 records predate the extension of the router to 64K E128.
# Pin the complete measurements for offline reports. Live reruns must
# still match the current source hash.
ARCHIVES = {
    "prefill": (
        "e76ebf03c3b4d67eddbb9b8d136f25e904fb6dc99861816ca50322bd38118783",
        "cdb534f85935cd6efd1ed3160aaefa45d0ccea71ca8f935334dc02b2774c8def",
    ),
    "banks": (
        "8bc77860ad5ab8aefe909110b88b0ebc7fd8396e811f41beb8cfc5664511a779",
        "d161763d82f78345a596f40e5b4ff4782bb4de3e1fee5fedfccbde5f43c86197",
    ),
}


def measurement(path, study_name, shard, current):
    raw = path.read_bytes()
    record = json.loads(raw)
    if (
        record["source"] != current
        and sha256(raw).hexdigest() != ARCHIVES[study_name][shard]
    ):
        raise ValueError("Unexpected measurement source or modified archive")
    return record


def paired(row, reverse):
    key = row["other"]
    samples = row["samples"]
    if len(samples) != 32 or any(
        not (isfinite(r["us"]) and r["us"] > 0) for r in samples
    ):
        raise ValueError("Invalid timing samples")
    ratios = []
    for g, seq in enumerate(study.prof.ORDERS):
        group = [r for r in samples if r["group"] == g]
        if [r["arm"] for r in group] != [
            key if (s == "B") ^ reverse else "nv" for s in seq
        ]:
            raise ValueError("Measurement order changed")
        ratios.append(
            median(r["us"] for r in group if r["arm"] == key)
            / median(r["us"] for r in group if r["arm"] == "nv")
        )
    if ratios != row["groups"] or median(ratios) != row["nv_speedup"]:
        raise ValueError("Group ratio mismatch")
    result = {
        "other": key,
        "tokens": row["tokens"],
        "speed": median(ratios),
        "min": min(ratios),
        "max": max(ratios),
    }
    for name, label in [("nv", "nv"), ("other", key)]:
        actual = study.prof.stats([s["us"] for s in samples if s["arm"] == label])
        if actual != row[name + "_us"] or actual["n"] != 16:
            raise ValueError("Incorrect latency statistics")
        result.update({f"{name}_{k}": v for k, v in actual.items()})
    return result


def report():
    times = []
    scores = []
    cold = []
    for i in (0, 1):
        r = measurement(study.DEST / f"prefill{i}.json", "prefill", i, study.source())
        control = json.loads((study.saved.OUT / f"setup-moe82-{i}.json").read_text())
        if (
            r["meta"] != control["meta"]
            or r["shard"] != i
            or r["policy"] != json.loads(json.dumps(asdict(study.exp.POLICY)))
            or r["orders"] != list(study.prof.ORDERS)
            or r["replays"] != 16
            or not r["observations"]
        ):
            raise ValueError("Unmatched inference run")
        expected = set(product(TOKENS, study.MODES[1:]))
        if {(t["tokens"], t["other"]) for t in r["timings"]} != expected or len(
            r["timings"]
        ) != len(expected):
            raise ValueError("Missing pairs")
        for row in r["timings"]:
            times.append({"gpu": i, **paired(row, bool(i))})
        for mode in study.MODES:
            block = r["modes"][mode]
            for j, shape in enumerate(study.setup.SHAPES):
                n = shape[0] * shape[1]
                cap = r["captures"][str(n)][mode]
                v = block["calls"][j]
                if (
                    tuple(cap["shape"]) != shape
                    or tuple(v["shape"]) != shape
                    or not 0 <= cap["eager_relative_l2"] < 0.4
                ):
                    raise ValueError("Invalid capture")
                if (
                    mode in ("nv", "hybrid")
                    and v["hash"]
                    != control["modes"]["nv" if mode == "nv" else "mx"]["calls"][j][
                        "hash"
                    ]
                ):
                    raise ValueError("Eager identity mismatch")
                cold.append(
                    {
                        "gpu": i,
                        "mode": mode,
                        "tokens": n,
                        "bytes": block["bytes"],
                        "prepare_s": block["prepare_s"],
                        "first_s": v["first_s"],
                        "compile_s": cap["compile_s"],
                        "compiled_eager_l2": cap["eager_relative_l2"],
                    }
                )
            for stage, data in (
                ("eager", block["scores"]),
                ("compiled", r["captures"]["8192"][mode]["compiled_quality"]),
            ):
                if (
                    len(data["batches"]) != 16
                    or not 0 < data["loss"] < 10
                    or not 0 <= data["accuracy"] <= 1
                ):
                    raise ValueError("Invalid score")
                scores.append(
                    {
                        "gpu": i,
                        "mode": mode,
                        "stage": stage,
                        "loss": data["loss"],
                        "accuracy": data["accuracy"],
                    }
                )
    for name, rows in [("times", times), ("scores", scores), ("startup", cold)]:
        write(study.DEST / (name + ".csv"), rows)


if __name__ == "__main__":
    report()
