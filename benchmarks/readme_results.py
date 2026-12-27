"""Build the README tables and a portable record of the complete paired study."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean

from .readme_bench import ATTENTION, CASES, summarize

PHASES = ("forward", "backward", "joint", "inference")
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")
LABELS = {
    ("linear", "mxfp8"): "MXFP8 linear",
    ("linear", "nvfp4"): "NVFP4 linear",
    ("mlp", "mxfp8"): "MXFP8 SwiGLU",
    ("mlp", "nvfp4"): "NVFP4 SiTU GLU",
    ("moe", "mxfp8"): "MXFP8 BalancedMoE",
    ("moe", "nvfp4"): "NVFP4 BalancedMoE",
    ("attention", "mxfp8"): "MXFP8 attention",
}


def read_rows(root, *, dynamic=False):
    """Require the whole panel. A failed case must not silently improve a mean."""
    devices = {}
    rows = []
    for name, shape in {**CASES, **ATTENTION}.items():
        if dynamic and shape[0] != "linear":
            continue
        for fmt in ("mxfp8",) if name in ATTENTION else ("mxfp8", "nvfp4"):
            row = json.loads((root / f"{name}-{fmt}.json").read_text())
            if (row["case"], row["fmt"], tuple(row["shape"])) != (name, fmt, shape):
                raise ValueError(f"Inconsistent case {name} {fmt}")
            if shape[0] == "linear":
                mode = row["plans"].get("inference_weight", "prepacked")
                if mode != ("dynamic" if dynamic else "prepacked"):
                    raise ValueError("Unexpected inference mode")
                row["plans"]["inference_weight"] = mode
            for key in ("gpu", "before", "after"):
                gpu = row[key]
                gpu["board"] = devices.setdefault(gpu.pop("uuid"), len(devices))
                if gpu["board"] != row["gpu"]["board"]:
                    raise ValueError("GPU changed within a measurement")
            groups = row["groups_ms"]
            if tuple(g["order"] for g in groups) != ORDERS or any(
                len(g[a]) != 4 for g in groups for a in "AB"
            ):
                raise ValueError(f"Incomplete timing groups for {name} {fmt}")
            if summarize(groups) != row["summary"]:
                raise ValueError(f"Timing mismatch for {name} {fmt}")
            rows.append(row)
    if len({(r["torch"], r["cuda"], r["commit"]) for r in rows}) != 1:
        raise ValueError("Mixed software stacks")
    return rows


def tuning(root):
    sessions = defaultdict(list)
    phases = {}
    for path in (root / "cache").rglob("observations.jsonl"):
        with path.open() as events:
            for line in events:
                record = json.loads(line)
                sessions[record["session_id"]].append(record["outcome"])
                for key in record.get("features", {}):
                    if key.startswith("context.workload.phase="):
                        phases[record["session_id"]] = key.split("=", 1)[1]
    entries = []
    for path in sorted((root / "cache/runtime_winners").rglob("*.json")):
        data = json.loads(path.read_text())
        meta = data["metadata"]
        evidence = meta.get("tuning_evidence", {})
        trials = evidence.get("attempted_trials")
        if trials is None and "trials" in meta:
            trials = 1 + len(meta["trials"])  # seed plus challengers
        if "timings_ms" in meta:
            trials = len(meta["timings_ms"])
        entry = {k: data[k] for k in ("family", "problem", "variant", "config_id", "config")}
        entry.update(attempts=trials, stop=evidence.get("admission_stop"))
        outcomes = sessions.get(evidence.get("session_id"))
        if outcomes:
            entry["statuses"] = dict(Counter(t["status"] for t in outcomes))
            entry["reported_compile_ms"] = sum(t.get("compile_ms") or 0 for t in outcomes)
        phase = meta.get("phase") or phases.get(evidence.get("session_id"))
        if phase:
            entry["phase"] = phase
        entries.append(entry)
    return entries


def table(rows, dynamic):
    grouped = defaultdict(list)
    for row in rows:
        kind = "attention" if row["case"] in ATTENTION else row["shape"][0]
        grouped[kind, row["fmt"]].append(row["summary"])
    dynamic_speeds = {
        fmt: geometric_mean(r["summary"]["inference"]["speedup"] for r in dynamic if r["fmt"] == fmt)
        for fmt in ("mxfp8", "nvfp4")
    }
    lines = [
        "| RTX layer | Shapes | Train forward | Backward | Forward + backward | Inference | Packed-weight inference |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        group = grouped[key]
        means = [geometric_mean(r[p]["speedup"] for r in group) for p in PHASES]
        packed = "—"
        if key[0] == "linear":
            packed = f"{means[-1]:.2f}×"
            means[-1] = dynamic_speeds[key[1]]
        lines.append(
            f"| {label} | {len(group)} | " + " | ".join(f"{v:.2f}×" for v in means) + f" | {packed} |"
        )
    return "\n".join(lines)


def describe(row):
    name, shape = row["case"], row["shape"]
    if name in ATTENTION:
        lengths, q, kv, d, causal = shape
        pack = (
            f"{len(lengths)} × {lengths[0]}"
            if len(set(lengths)) == 1
            else f"{len(lengths)} packed, {sum(lengths):,} tokens"
        )
        return f"{pack} · {q}/{kv} heads · D{d} · {'causal' if causal else 'bidi'}"
    _kind, t, d, h, *rest = shape
    extra = f" · E{rest[0]} top-{rest[1]} · shared {rest[2]}" if rest else ""
    return f"{t:,} × {d} → {h}" + extra


def details(rows, entries, dynamic):
    lines = [
        "# Per-shape results",
        "",
        "[Method and reproduction](README.md) · [Raw measurements](measurements.json) · [Tuning decisions](tuning.json.gz)",
        "",
        table(rows, dynamic),
        "",
        "## Speedups over BF16",
        "",
        "Dimensions are tokens × model width → output width for linear layers or → gated hidden width for MLPs and experts. Attention lists query/KV heads and head width. The per-shape linear rows below use packed weights for inference. The next table compares both weight modes. The last column identifies the inference backend for attention.",
        "",
        "| Case | Format | Workload | Train forward | Backward | F+B | Inference | Backend |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ratios = " | ".join(f"{r['summary'][p]['speedup']:.2f}×" for p in PHASES)
        backend = r["plans"].get("inference_backend", "—")
        lines.append(f"| {r['case']} | {r['fmt']} | {describe(r)} | {ratios} | {backend} |")
    lines.extend(
        [
            "",
            "## Linear inference with and without offline packing",
            "",
            "Both columns use the same BF16 control definition. The dynamic run repeats training as a consistency check. Only its no-grad inference column appears here. [Dynamic run samples](dynamic.json)",
            "",
            "| Shape | Format | Packed weight | Dynamic weight |",
            "|---|---|---:|---:|",
        ]
    )
    packed = [r for r in rows if r["shape"][0] == "linear"]
    for a, b in zip(packed, dynamic, strict=True):
        speeds = " | ".join(f"{r['summary']['inference']['speedup']:.2f}×" for r in (a, b))
        lines.append(f"| {a['case']} | {a['fmt']} | {speeds} |")
    lines.extend(
        [
            "",
            "## Median microseconds",
            "",
            "Each cell gives BF16 / RTX across 16 observations per arm. The paired estimator above uses within-group ratios, so dividing these pooled medians can give a slightly different value.",
            "",
            "| Case | Format | Train forward | Backward | F+B | Inference |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        ratios = [" / ".join(f"{r['summary'][p]['median_ms'][a] * 1000:.1f}" for a in "AB") for p in PHASES]
        lines.append(f"| {r['case']} | {r['fmt']} | " + " | ".join(ratios) + " |")
    lines.extend(
        [
            "",
            "## Relative L2 differences from BF16",
            "",
            "Each value is the norm of the difference divided by the reference norm. Input means dX for layers and dQ for attention. The maximum covers all individual gradients, including scalar router parameters. A small reference gradient can produce a large relative difference. These are synthetic inputs and random upstream gradients.",
            "",
            "| Case | Format | Training output | Input gradient | Largest gradient difference | Inference output |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        train, *grads, pred = r["relative_l2"]
        index = grads.index(max(grads))
        if r["case"] in ATTENTION:
            label = ("Q", "K", "V")[index]
        elif r["shape"][0] == "moe":
            label = {
                0: "input",
                1: "router projection",
                2: "expert tokens",
                3: "router logit scale",
                4: "router bias",
            }.get(index, "expert weight")
        else:
            label = ("input", "weight")[index] if len(grads) == 2 else ("input", "gate/up", "down")[index]
        lines.append(
            f"| {r['case']} | {r['fmt']} | {train:.2%} | {grads[0]:.2%} | {max(grads):.2%} ({label}) | {pred:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Tuning coverage",
            "",
            "A search can serve multiple rows. Attention counts the default schedule and recorded challengers. Other entries count attempted trials from the persistent tuning records. A search can stop early or reject a candidate.",
            "",
            "| Component | Searches | Attempts per search |",
            "|---|---:|---|",
        ]
    )
    for family in sorted({e["family"] for e in entries}):
        counts = Counter(e["attempts"] for e in entries if e["family"] == family)
        desc = ", ".join(f"{v} × {k}" if k else f"{v} unreported" for k, v in sorted(counts.items()))
        lines.append(f"| `{family}` | {sum(counts.values())} | {desc} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    rows = read_rows(opts.input)
    dynamic = read_rows(opts.input / "dynamic", dynamic=True)
    entries = tuning(opts.input)
    opts.output.mkdir(exist_ok=True, parents=True)
    decisions = json.dumps(entries, indent=2, allow_nan=False).encode()
    (opts.output / "tuning.json.gz").write_bytes(gzip.compress(decisions, mtime=0))
    for name, data in (("measurements", rows), ("dynamic", dynamic)):
        (opts.output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (opts.output / "results.md").write_text(details(rows, entries, dynamic))
    print(table(rows, dynamic))


if __name__ == "__main__":
    main()
