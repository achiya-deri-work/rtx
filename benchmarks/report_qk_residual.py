"""Pair Q/K policies across seeds, including historical controls after checking data identity."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

from benchmarks.report_saved_glu import score


ARMS = {"qk": "output", "qk_input": "input", "qk_residual": "residual"}


def compare(records):
    pairs = {}
    for run in records:
        m, arm = run["meta"], run["arm"]
        if run["policy"] != ["mxfp8", ARMS[arm], "bf16", "bf16"]:
            raise ValueError("incorrect precision arm")
        if arm in pairs.setdefault(m["seed"], {}):
            raise ValueError("duplicate seed and arm")
        pairs[m["seed"]][arm] = run
    seeds = sorted(pairs)
    base = pairs[seeds[0]]["qk_input"]
    targets = [b[1] for b in base["common"]["batches"]]
    for seed, group in pairs.items():
        if set(group) != set(ARMS):
            raise ValueError(f"incomplete seed {seed}")
        ref = group["qk_input"]
        for r in group.values():
            m = r["meta"]
            if (dict(m, seed=None, source=None) != dict(base["meta"], seed=None, source=None)
                    or len(r["history"]) != m["steps"] or r["parameters"] != base["parameters"]
                    or any(r[k] != ref[k] for k in ("initial", "stream"))
                    or r["curve"][-1]["digest"] != r["stream"] or r["curve"][-1]["step"] != m["steps"]
                    or [(v["step"], v["digest"]) for v in r["curve"]] !=
                       [(v["step"], v["digest"]) for v in ref["curve"]]
                    or any([b[1] for b in r[k]["batches"]] != targets for k in ("common", "native"))):
                raise ValueError(f"mismatched seed {seed}")
    result = dict(seeds=seeds, targets=int(sum(targets)), steps=base["meta"]["steps"])
    for mode in ("common", "native"):
        scores = {a: [score(pairs[s][a], mode) for s in seeds] for a in ARMS}
        table = {"mean_bits": {a: mean(v) for a, v in scores.items()}}
        for a, b in (("qk", "qk_input"), ("qk_residual", "qk_input"), ("qk_residual", "qk")):
            delta = [x-y for x, y in zip(scores[a], scores[b])]
            table[f"{a}-{b}"] = dict(mean=mean(delta), sd=stdev(delta) if len(seeds)>1 else None,
                                      by_seed=delta, wins=sum(x < 0 for x in delta))
        result[mode] = table
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    records = []
    for path in args.inputs:
        rows = ([json.loads(f.read_text()) for f in sorted(path.glob("bidi_silu_*_qk*.json"))]
                if path.is_dir() else json.loads(gzip.decompress(path.read_bytes())))
        records.extend(v for v in rows if v["arm"] in ARMS and v["meta"]["task"] == "bidi"
                       and v["meta"]["activation"] == "silu")
    summary = compare(records)
    raw = json.dumps(records, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"training.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2) + "\n")
