"""Audit paired saved-state runs, archive raw records, and report seed-level differences."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev


def score(run, mode):
    rows = run[mode]["batches"]
    loss, n, hits = map(sum, zip(*rows, strict=True))
    bits = loss / n / math.log(2)
    if (n != run[mode]["targets"] or not math.isclose(bits, run[mode]["bits"])
            or not math.isclose(hits / n, run[mode]["accuracy"])):
        raise ValueError("inconsistent validation totals")
    return bits


def summarize(records, base):
    pairs = {}
    for r in records:
        m = r["meta"]
        seed, arm = m["seed"], r["arm"]
        if arm in pairs.setdefault(seed, {}):
            raise ValueError(f"duplicate {seed} {arm}")
        pairs[seed][arm] = r
        if (len(r["history"]) != m["steps"] or r["curve"][-1]["step"] != m["steps"]
                or r["curve"][-1]["digest"] != r["stream"]):
            raise ValueError(f"incomplete run {seed} {arm}")
        for mode in ("native", "common"):
            score(r, mode)
    seeds = sorted(pairs)
    first = pairs[seeds[0]]
    arms = list(sorted(first))
    if base not in arms or len(arms) < 2:
        raise ValueError(f"need {base} and at least one other arm")
    targets = [b[1] for b in first[base]["common"]["batches"]]

    def stream(r):
        return [(item["step"], item["digest"]) for item in r["curve"]]

    for seed, runs in pairs.items():
        if sorted(runs) != arms:
            raise ValueError(f"unpaired arms for seed {seed}")
        for arm, r in runs.items():
            if (dict(r["meta"], seed=0) != dict(first[base]["meta"], seed=0)
                    or r["parameters"] != first[base]["parameters"] or r["policy"] != first[arm]["policy"]
                    or any(r[k] != runs[base][k] for k in ("initial", "stream"))
                    or stream(r) != stream(runs[base])
                    or any([b[1] for b in r[mode]["batches"]] != targets for mode in ("native", "common"))):
                raise ValueError(f"unmatched comparison {arm} seed {seed}")

    def compare(a, b):
        result = {}
        for mode in ("common", "native"):
            bits = [score(pairs[s][a], mode) for s in seeds]
            delta = [v - score(pairs[s][b], mode) for s, v in zip(seeds, bits)]
            result[mode] = dict(bits=mean(bits), delta=mean(delta), by_seed=delta,
                                sd=stdev(delta) if len(seeds) > 1 else None)
        result["identical_history"] = all(p[a]["history"] == p[b]["history"] for p in pairs.values())
        return result

    contrasts = {f"{a}-{b}": compare(a, b) for a, b in
                 [("qk", "qk_input"), ("both", "glu"), ("both", "qk"), ("glu", "saved")]
                 if a in arms and b in arms}
    return dict(seeds=seeds, reference=base, parameters=first[base]["parameters"],
                targets=int(sum(targets)), windows=len(targets), contrasts=contrasts,
                results={a: compare(a, base) for a in arms})


def report(records):
    # Each projection recipe and activation needs its own reference.
    json.dumps(records, allow_nan=False)
    groups = {}
    for r in records:
        family, base = "encoder", "bf16"
        if r["arm"].startswith("native_"):
            family, base = "native_mlp", "native_recompute"
        elif r["arm"].startswith("standalone_"):
            family, base = "standalone", "standalone_bf16"
        name = "_".join((r["meta"]["task"], r["meta"]["activation"], family))
        groups.setdefault((name, base), []).append(r)
    if not groups:
        raise ValueError("no results")
    return {name: summarize(group, base) for (name, base), group in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="run directories or records.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in args.inputs:
        if path.is_dir():
            records.extend(json.loads(f.read_text()) for f in sorted(path.glob("*.json")))
        else:
            records.extend(json.loads(gzip.decompress(path.read_bytes())))
    summary = report(records)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.output / "records.json.gz").write_bytes(gzip.compress(json.dumps(records).encode(), mtime=0))
