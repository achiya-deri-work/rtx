"""Verify the model, data, direction and replay histories before reporting scale."""

import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from .compare_situ_h128_scale import CONTROL, CORPUS
from .eden_matrix import HOLDOUT
from .report_nvfp4_tail import write
from .report_situ_h128_dx import ROOT, load
from .report_situ_published_model import audit
from .score_nvfp4_goal import quantile

CASES = {
    "origin": (0, 4, 32768),
    "base": (0, 4, 65536),
    "long": (0, 4, 65536),
    "shallow": (1, 4, 32768),
    "deep": (1, 8, 32768),
}


def hashes(tokens):
    import numpy as np

    raw = np.load(CORPUS, mmap_mode="r")
    count = (tokens // 512) * 513
    if len(raw) < (524 + HOLDOUT) * count:
        raise ValueError("Held-out bytes overlap training")

    def digest(x):
        h = sha256()
        for i in range(0, len(x), 1 << 20):
            h.update(x[i : i + (1 << 20)].astype("int64").tobytes())
        return h.hexdigest()

    return digest(raw[: 524 * count]), digest(raw[-HOLDOUT * count :])


def verify(name, rec, ref, device, data):
    gpu, depth, n = CASES[name]
    audit(rec, depth=depth)
    for key in (
        "schedule",
        "router",
        "selected",
        "front",
        "nv",
        "mx_variant",
        "seq",
        "gap_s",
        "repeats",
        "graph_cast",
        "share_input",
        "align_head",
        "prenorm",
        "core",
        "plan",
        "gpu",
        "cuda",
        "deterministic",
        "torch",
        "experts",
        "opt",
        "control",
    ):
        if rec[key] != ref[key]:
            raise ValueError(("Changed schedule or runtime", key))
    order = [
        s.translate(str.maketrans("AB", "BA")) if gpu else s for s in ref["orders"]
    ]
    if (
        rec["device"] != device
        or rec["reverse"] != bool(gpu)
        or rec["orders"] != order
        or rec["tokens"] != n
        or rec["bank"] != [128, n // 32, 4, 768, 128]
        or (rec["data"], rec["validation"]) != data
        or rec.get("tall", False) != (name == "long")
        or rec.get("inline_phases", False) != bool(gpu)
        or (name != "origin" and not rec["eval_no_grad"])
    ):
        raise ValueError("Changed workload or pairing")
    shared = (257 + 1) * 768
    if rec["params"] != shared + (ref["params"] - shared) * depth // 4:
        raise ValueError("Unexpected parameter count")
    if depth == 4 and rec["init"] != ref["init"]:
        raise ValueError("Changed starting weights")
    for arm in ("mx", "publish"):
        setup = rec["setup"][arm]
        if not (
            0 < rec["resident_bytes"][arm] <= setup["peak_extra_bytes"]
            and isfinite(setup["seconds"])
            and setup["seconds"] > 0
        ):
            raise ValueError("Missing setup or memory")


def summary(name, rec):
    gpu, depth, n = CASES[name]
    row = {
        "case": name,
        "gpu": gpu,
        "depth": depth,
        "tokens": n,
        "params": rec["params"],
    }
    for arm, key in (("mx", "mx"), ("publish", "nv")):
        samples = [t for g in rec["groups"] for t in g[arm]]
        phases = rec["phase_ms"][arm]
        for q in (50, 95, 99):
            row[f"{key}_p{q}_ms"] = quantile(samples, q / 100)
        row[f"{key}_targets_s"] = round(1000 * n / median(samples))
        for phase, vals in zip(
            ("fwd", "bwd", "opt"), zip(*phases, strict=True), strict=True
        ):
            row[f"{key}_{phase}_ms"] = median(vals)
        row[f"{key}_fb_ms"] = median(f + b for f, b, _ in phases)
        row[f"{key}_setup_s"] = rec["setup"][arm]["seconds"]
        row[f"{key}_peak_mib"] = rec["setup"][arm]["peak_extra_bytes"] / 2**20
        row[f"{key}_loss"], row[f"{key}_accuracy"] = rec["checks"][-1]["validation"][
            arm
        ]
    row["fb"] = row["mx_fb_ms"] / row["nv_fb_ms"]
    row["speed"] = row["mx_p50_ms"] / row["nv_p50_ms"]
    row["min_group"] = min(rec["ratios"])
    row["max_group"] = max(rec["ratios"])
    row["remaining_ms"] = row["nv_p50_ms"] - row["mx_p50_ms"] / 1.30
    return row


def check_match(candidate, fallback):
    for key in ("history", "checks", "init"):
        if fallback[key] != candidate[key]:
            raise ValueError(("Changed 64K trajectory", key))


def columns(raw, device):
    from .report_trained_moe_prefill import paired

    if raw["device"] != device or [r["tokens"] for r in raw["timings"]] != [
        "column",
        "assignment",
        "sinkhorn",
    ]:
        raise ValueError("Changed routing stages or GPU")
    for record in raw["timings"]:
        values = paired(record, False)
        if values["other"] != "fallback":
            raise ValueError("Changed router control")
        row = {
            "stage": values["tokens"],
            "speed": values["speed"],
            "min": values["min"],
            "max": values["max"],
        }
        for key, arm in (("nv", "tall"), ("other", "fallback")):
            for field in ("n", "p50", "p95", "p99"):
                row[f"{arm}_{field}"] = values[f"{key}_{field}"]
        yield row


def report(root):
    ref = load(CONTROL)
    devices = (ref["device"], load(ROOT / "hdxorder64.json")["device"])
    data = {n: hashes(n) for n in (32768, 65536)}
    runs = {"origin": ref}
    rows = []
    for name, (gpu, depth, n) in CASES.items():
        if name != "origin":
            runs[name] = load(root / f"{name}.json")
        rec = runs[name]
        verify(name, rec, ref, devices[gpu], data[n])
        if name == "long":
            check_match(rec, runs["base"])
        if name == "shallow" and rec["history"] != ref["history"]:
            raise ValueError("Changed 32K training trace")
        rows.append(summary(name, rec))
    stages = list(columns(load(root / "columns.json"), devices[0]))
    write(root / "summary.csv", rows)
    write(root / "columns.csv", stages)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
