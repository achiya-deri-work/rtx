"""Summarize packed training captures. No GPU dependencies."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import geometric_mean, median, quantiles

MODELS = ("dense512", "dense1024", "moe303", "e128", "moe1b")
RECIPES = ("mx", "hybrid", "nv")
OPTS = ("AdamW", "Muon")


def read_json(path):
    return json.loads(path.read_text())


def layers(root):
    records = []
    for i in range(36):
        folder = root / f"panel{i % 2}"
        case = read_json(folder / f"case{i}.json")
        replay = read_json(folder / f"replay{i}.json")
        assert case["index"] == i == replay["index"]
        assert case["arms"]["balanced"]["selection"] == replay["arms"]["balanced"]["selection"]
        assert len(case["arms"]) == 4
        case["cache_replay"] = replay["arms"]["balanced"]["selection"]
        records.append(case)
    return records


def search_stats(records):
    efficiencies = []
    for case in records:
        arms = case["arms"]
        for a in ("1", "4", "8"):
            times = {k: v["ms"][a] for k, v in arms.items()}
            efficiencies.append(min(times.values()) / times["balanced"])
    return {
        "n": len(efficiencies),
        "median": median(efficiencies),
        "p10": quantiles(efficiencies, n=10, method="inclusive")[0],
        "worst": min(efficiencies),
        "below95": sum(x < 0.95 for x in efficiencies),
    }


def model_case(folder, name, opt, recipe):
    stem = f"{name}-{recipe}-{opt}-balanced"
    paired = folder / f"{stem}-AB.json"
    if paired.is_file():
        record = read_json(paired)
        record["paired"] = True
    else:
        first, second = [read_json(folder / f"{stem}-{k}.json") for k in "AB"]
        assert all(first[k] == second[k] for k in first if k != "arms")
        record = {**first, "arms": {**first["arms"], **second["arms"]}, "paired": False}
    assert record["compiled"] and record["gap"] == 4
    assert record["optimizer"] == opt and record["recipe"] == recipe
    a, b = [record["arms"][k] for k in "AB"]
    assert a["parameters"] == b["parameters"] and abs(a["initial"] - b["initial"]) < 0.01
    for stats in (a, b):
        assert len(stats["samples"]) == 16 and median(stats["samples"]) == stats["ms"]
    if record["paired"]:
        record["group_speedups"] = [
            median(a["samples"][i : i + 4]) / median(b["samples"][i : i + 4]) for i in range(0, 16, 4)
        ]
    record["speedup"] = a["ms"] / b["ms"]
    record["model"] = name
    return record


def summarize(records):
    paired = [r["speedup"] for r in records if r["paired"]]
    moe = [r["speedup"] for r in records if r["model"] in MODELS[2:]]
    ratios = [r["speedup"] for r in records]
    return {
        "paired_n": len(paired),
        "paired_geomean": geometric_mean(paired),
        "paired_moe_geomean": geometric_mean(
            r["speedup"] for r in records if r["paired"] and r["model"] in MODELS[2:]
        ),
        "geomean": geometric_mean(ratios),
        "moe_geomean": geometric_mean(moe),
        "over_2pct_slower": sum(x < 0.98 for x in ratios),
        "worst": min(ratios),
    }


def table(records):
    lines = [
        "| Encoder | Optimizer | MXFP8 | Hybrid | NVFP4 | Packed NVFP4 / MXFP8 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        for opt in OPTS:
            row = [r for r in records if r["model"] == name and r["optimizer"] == opt]
            assert [r["recipe"] for r in row] == list(RECIPES)
            ratio = row[0]["arms"]["B"]["ms"] / row[2]["arms"]["B"]["ms"]
            cells = [name, opt, *[f"{r['speedup']:.3f}×" for r in row], f"{ratio:.3f}×"]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def followups(root):
    results = {}
    for path in sorted(root.glob("panel*/confirm*.json")):
        results[f"frozen_{path.stem}"] = read_json(path)
    for path in sorted(root.glob("updated*/case*.json")):
        case = read_json(path)
        replay = read_json(path.parent / f"replay{case['index']}.json")
        case["cache_replay"] = replay["arms"]["balanced"]["selection"]
        assert case["cache_replay"] == case["arms"]["balanced"]["selection"]
        results[f"{path.parent.name}_{path.stem}"] = case
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    search = layers(args.root)
    models = [model_case(args.root / "full", n, o, r) for n in MODELS for o in OPTS for r in RECIPES]
    payload = {
        "layers": search,
        "followups": followups(args.root),
        "models": models,
        "search_summary": search_stats(search),
        "model_summary": summarize(models),
    }
    print(payload["search_summary"])
    print(payload["model_summary"])
    print(table(models))
    args.output.write_bytes(
        gzip.compress(json.dumps(payload, sort_keys=True, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
