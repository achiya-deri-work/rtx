"""Bundle full-trajectory E128 replays separately from synthetic optimizer timings."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median

ROOT = Path("docs")
MODELS = ("dense512", "dense1024", "moe303", "e128", "moe1b")


def ratio(a, b):
    return median(a) / median(b)


def replay(root, opt):
    data = json.loads((root / f"{opt}.json").read_text())
    with (ROOT / "nvfp4_goal/masked_e128/depth8/tuned/updates.csv").open() as f:
        ref = next(
            row
            for row in csv.DictReader(f)
            if row["optimizer"] == opt and row["precision"] == "nv" and int(row["seed"]) == data["seed"]
        )
    assert data["steps"] == 1500
    a, b = ([r[0] for r in data["windows"][k]] for k in "AB")
    assert len(a) == len(b) == 16
    data.update(
        speedup=ratio(a, b),
        groups=[ratio(a[i : i + 4], b[i : i + 4]) for i in range(0, 16, 4)],
        archived_ms=float(ref["wall_ms_p50"]),
        throughput_fraction=float(ref["wall_ms_p50"]) / median(b),
    )
    print(opt, median(a), median(b), data["speedup"], data["throughput_fraction"], min(data["groups"]))
    return data


def table(cases):
    """Compare complete packed steps. The separate precision runs are descriptive."""
    for model in MODELS:
        suffix = "B" if model == "moe1b" else "AB"
        for opt in ("AdamW", "Muon"):
            current = cases[f"{model}-nv-{opt}-balanced-{suffix}"]
            mx = cases[f"{model}-mx-{opt}-balanced-B"]
            assert current["spec"] == mx["spec"] and current["torch"] == mx["torch"]
            assert current["gpu"] == mx["gpu"] and not current.get("delayed", False)
            packed = current["arms"]["B"]
            wall = packed["ms"]
            dynamic = f"{current['speedup']:.3f}×" if suffix == "AB" else "—"
            yield (
                f"| {model} | {current['spec'][-1] * 512:,} | {opt} | {current['prior_ms']:.2f} | "
                f"{wall:.2f} | {packed['phase_medians'][1]:.2f} | {current['prior_ms'] / wall:.3f}× | "
                f"{dynamic} | {mx['arms']['B']['ms'] / wall:.3f}× |"
            )


def report(root):
    replays = {opt: replay(root, opt) for opt in ("adamw", "muon")}
    with gzip.open(ROOT / "packed_training_qualification.json.gz") as f:
        old = {(v["model"], v["optimizer"]): v for v in json.load(f)["models"] if v["recipe"] == "nv"}
    cases = {}
    for path in sorted((root / "models").glob("*.json")):
        entry = json.loads(path.read_text())
        model = path.name.split("-")[0]
        assert entry["compiled"] and entry["effort"] == "balanced" and entry["gap"] == 4
        assert all(len(a["samples"]) == 16 for a in entry["arms"].values())
        if entry["recipe"] == "nv":
            prior = old[model, entry["optimizer"]]
            assert prior["spec"] == entry["spec"] and prior["torch"] == entry["torch"]
            entry["prior_ms"] = prior["arms"]["B"]["ms"]
        b = entry["arms"]["B"]
        b["phase_medians"] = [median(x) for x in zip(*b["fb_update_ms"], strict=True)]
        if "A" in entry["arms"]:
            a = entry["arms"]["A"]
            entry["groups"] = [
                ratio(a["samples"][i : i + 4], b["samples"][i : i + 4]) for i in range(0, 16, 4)
            ]
        print(
            path.stem,
            round(b["ms"], 3),
            *(round(x, 3) for x in b["phase_medians"]),
            round(entry.get("speedup", 0), 3),
            round(entry.get("prior_ms", 0) / b["ms"], 3),
            b.get("repairs", 0),
        )
        cases[path.stem] = entry
    for opt in ("AdamW", "Muon"):
        assert f"e128-nv-{opt}-balanced-delayed" in cases
    print(*table(cases), sep="\n")
    raw = json.dumps({"replays": replays, "synthetic": cases}, sort_keys=True, allow_nan=False).encode()
    (ROOT / "packed_gram.json.gz").write_bytes(gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
