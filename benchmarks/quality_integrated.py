"""Audit two-arm integrated FFN search and reproduce the runtime prior."""

import argparse
import gzip
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

from .quality_deployment import AFFINITY
from .quality_promotion import ARMS
from .quality_release import checks, score, timing
from .search_learning import write

PAIR = ARMS[:2]


def bundle(archive, dest):
    assets = json.loads(gzip.decompress(archive.read_bytes()))["assets"]
    rules = assets["rules.json"]
    for rule in rules:
        # No board preference in the portable proposal library.
        rule["board"] = ""
    payload = {"schema": 1, "model": assets["quality_model.json"], "rules": rules}
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    dest.write_bytes(gzip.compress(data, mtime=0))
    print(hashlib.sha256(dest.read_bytes()).hexdigest())


def diagnostic(root, case):
    """Prepare a fresh replay using only recorded winners. Never change original evidence."""
    row = score(root, case, arms=PAIR)
    idx = case["index"]
    paired = row["stats"]["ratios"]
    if row["stats"]["decision"] == "identical":
        return
    if max(paired) / min(paired) > 1.02:
        copy_pair(root, idx, "repeat")
    if not row["stats"]["same_affinity"]:
        copy_pair(root, idx, "pinned")


def copy_pair(root, idx, mode):
    out = root / mode
    out.mkdir(exist_ok=True)
    shutil.copyfile(root / "panel.json", out / "panel.json")
    for arm in PAIR:
        name = f"{idx}-{arm}"
        src = root / name
        dst = out / name
        doc = json.loads((src / "result.json").read_text())
        if dst.exists():
            raise ValueError(f"diagnostic already exists: {dst}")
        dst.mkdir()
        for i, w in enumerate(doc["winners"]):
            f = w["family"]
            source = src
            if mode == "pinned" and f == AFFINITY and arm == "quality":
                source = root / f"{idx}-current"
                ref = json.loads((source / "result.json").read_text())
                doc["winners"][i] = next(r for r in ref["winners"] if r["family"] == f)
            folder = Path("cache/runtime_winners") / f
            shutil.copytree(source / folder, dst / folder)
        doc["diagnostic"] = mode
        write(dst / "result.json", doc)
    print(mode, idx)


def summarize(rows):
    valid = [r for r in rows if r["checks"]["quality"]["valid"]]
    wins = Counter(r["stats"]["decision"] for r in valid)
    ratios = [
        r["stats"]["speedup"] if r["stats"]["decision"] != "identical" else 1.0
        for r in valid
    ]
    return {
        "count": len(rows),
        "valid": len(valid),
        "decisions": dict(wins),
        "geomean": geometric_mean(ratios) if ratios else None,
        "median": median(ratios) if ratios else None,
        "max_relative_l2": max(r["checks"]["quality"]["max_l2"] for r in rows),
        "changed_tokens": sum(r["checks"]["quality"]["changed_tokens"] for r in rows),
        "wall_medians_s": {a: median(r["cold"][a]["wall"] for r in rows) for a in PAIR},
        "wall_total_s": {a: sum(r["cold"][a]["wall"] for r in rows) for a in PAIR},
        "planning_median_s": median(r["cold"]["quality"]["planning_s"] for r in rows),
        "trials": {
            a: sum(w["trials"] for r in rows for w in r["cold"][a]["winners"].values())
            for a in PAIR
        },
    }


def collect(root):
    rows = []
    for case in json.loads((root / "panel.json").read_text()):
        i = case["index"]
        row = score(root, case, arms=PAIR)
        if any(
            not s.get("plan")
            for s in json.loads((root / f"{i}-quality/result.json").read_text())[
                "searches"
            ]
        ):
            raise ValueError("opening was not installed")
        for mode in ("repeat", "pinned"):
            path = root / mode / f"{i}-replay/result.json"
            if not path.exists():
                continue
            extra = json.loads(path.read_text())
            if (
                extra["case"] != case
                or extra["env"] != row["env"]
                or extra["gap"] != row["gap"]
            ):
                raise ValueError("diagnostic environment changed")
            for arm in PAIR:
                expected = row["arms"][arm]["resolved"].copy()
                if mode == "pinned":
                    expected[AFFINITY] = row["arms"]["current"]["resolved"][AFFINITY]
                if extra["arms"][arm]["resolved"] != expected:
                    raise ValueError("wrong diagnostic schedule")
            row[mode] = {
                "timing": timing(extra["blocks"], arms=PAIR),
                "checks": checks(extra, "quality"),
                "blocks": extra["blocks"],
            }
        rows.append(row)
    return {
        "all": summarize(rows),
        "dense": summarize([r for r in rows if not r["case"]["spec"]["experts"]]),
        "moe": summarize([r for r in rows if r["case"]["spec"]["experts"]]),
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("bundle", "diagnostics", "collect"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--board", type=int)
    args = p.parse_args()
    if args.action == "diagnostics":
        for c in json.loads((args.root / "panel.json").read_text()):
            if args.board in (None, c["board"]):
                diagnostic(args.root, c)
    elif args.out is None:
        p.error("need an output path")
    elif args.action == "collect":
        write(args.out, collect(args.root))
    else:
        bundle(args.root, args.out)


if __name__ == "__main__":
    main()
