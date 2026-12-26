"""Audit dense training, continuation and inference records without a GPU."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from .report_masked_dense import SHAPES

ROOT = Path("docs/nvfp4_goal/masked_dense")
ROLES = ["qkv", "out", "situ"]


def reference_dir(width, opt):
    if width == 512:
        return ROOT / "refresh/overlap"
    if width == 1024:
        return ROOT / ("refresh/confirm1024" if opt == "muon" else "d1024")
    raise ValueError(width)


def check_retention(item, *, reload=True):
    phases = item["phases"]
    if reload:
        assert phases["qualification_trials"] == 0
    base, packed = phases["bf16"], phases["columns"]
    assert not base["plan"]["prepack"] and packed["plan"]["prepack"]
    for phase in (base, packed):
        assert all(phase[key] > 0 for key in ("forward", "backward", "joint"))
    if packed["joint"] >= base["joint"]:
        assert item["plan"] == base["plan"]
        return
    matched = phases["matched"]
    assert matched["plan"] == dict(
        packed["plan"], prepack=False, fwd=base["plan"]["fwd"]
    )
    wins = packed["joint"] < matched["joint"] and (
        matched["backward"] - packed["backward"]
        > max(0, packed["forward"] - base["forward"])
    )
    fallback = (
        matched if all(matched[k] < base[k] for k in ("backward", "joint")) else base
    )
    assert item["plan"] == (packed if wins else fallback)["plan"]


def review(train, restart, trials, reference):
    ref = json.loads(reference)
    assert train["reference"] == sha256(reference).hexdigest()
    for key in (
        "opt",
        "device",
        "seed",
        "torch",
        "task",
        "orders",
        "init",
        "params",
        "recipe",
        "steps",
        "repeats",
        "data",
        "validation",
        "start_scores",
        "screen",
        "history",
    ):
        assert train[key] == ref[key], key
    width = train["recipe"]["width"]
    hidden, depth = SHAPES[width]
    assert train["recipe"]["depth"] == depth and train["recipe"]["hidden"] == hidden
    assert train["counts"] == {
        "situ": depth,
        "projections": 2 * depth,
        "bytes": {512: 125841408, 1024: 335560704}[width],
    }
    assert train["group_dense_muon"] == (train["opt"] == "muon")
    # The original D1024 AdamW control predates both metadata fields.
    if width != 1024 or train["opt"] != "adamw":
        assert train["counts"] == ref["counts"]
        assert train["group_dense_muon"] == ref["group_dense_muon"]
    assert train["seed"] == 741 and train["steps"] == 1500 and train["matched"]
    assert (
        train["recipe"]["attention"] == "bidirectional_bf16"
        and train["recipe"]["qk_norm"] == "rms"
    )
    for a, b in zip(train["rows"], ref["rows"], strict=True):
        for key in ("arm", "group", "step", "native", "common"):
            assert a.get(key) == b.get(key), key
    for clock in ("gpu_ms", "wall_ms"):
        for g, ratio in enumerate(train["ratios"][clock]):
            rows = [r for r in train["rows"] if r["group"] == g]
            assert "".join(r["arm"] for r in rows) == ref["orders"][g]
            a, b = [median(r[clock] for r in rows if r["arm"] == arm) for arm in "AB"]
            assert a / b == ratio
        assert len(train["ratios"][clock]) == 4
        assert min(train["ratios"][clock]) >= 1.25
    for key in ("opt", "device", "torch", "marks", "counts"):
        assert restart[key] == train[key], key
    assert restart["pid"] != train["pid"]
    assert [m["cursor"] for m in train["marks"]] == [1500, 1508]
    assert train["marks"][0]["history"] == train["history"]["B"][-8:]
    for key in ("rng", "history", "state"):
        assert train["marks"][0][key] != train["marks"][1][key]
    assert (
        restart["score"] == [r["native"] for r in train["rows"] if r["arm"] == "B"][-1]
    )
    assert [r["key"] for r in train["tuning"]] == ROLES * depth
    for i, (a, b) in enumerate(zip(train["tuning"], restart["tuning"], strict=True)):
        assert a["key"] == b["key"] and b["trials"] == 0
        assert a["trials"] in ((0, 32) if i < 3 else (0,))
        assert a["plan"] == b["plan"] == train["tuning"][i % 3]["plan"]
        if width == 1024 and a["key"] != "situ":
            check_retention(b)
            assert b["phases"] == restart["tuning"][i % 3]["phases"]
        rows = trials[a["key"]]
        assert len(rows) == 32 and all(
            r["status"] == "ok" and r["ms"] > 0 for r in rows
        )
        assert a["plan"] in [r["config"] for r in rows]
    inf = restart["inference"]
    assert [p["key"] for p in inf["plans"]] == ROLES * depth
    assert inf["plans"] == inf["plans"][:3] * depth
    assert inf["samples"] == inf["eager"]["tensors"] == 2
    assert (
        inf["compiled"] and inf["graph"] and inf["reuse"] and inf["observations"] == 16
    )
    assert inf["original"] == depth * 2 * (4 * width**2 + 3 * hidden * width)
    assert 0 < inf["buffers"] < inf["original"]
    return median(train["ratios"]["gpu_ms"]), min(train["ratios"]["gpu_ms"])


def collect(path):
    trials = {}
    for key in ROLES:
        raw = (path / "training" / key / "observations.jsonl").read_text().splitlines()
        trials[key] = [
            {
                "config": r["config"],
                "status": r["outcome"]["status"],
                "ms": r["outcome"]["median_ms"],
            }
            for r in map(json.loads, raw)
        ]
    return trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--width", type=int, choices=SHAPES, default=512)
    p.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Training and restart directories to archive",
    )
    args = p.parse_args()
    out = args.out or ROOT / ("stack" if args.width == 512 else "stack1024")
    for path in args.inputs:
        train, restart = [
            json.loads((path / f"{key}.json").read_bytes())
            for key in ("train", "restart")
        ]
        trials = collect(path)
        opt = train["opt"]
        assert opt in ("adamw", "muon")
        assert train["recipe"]["width"] == args.width
        review(
            train,
            restart,
            trials,
            (reference_dir(args.width, opt) / f"{opt}741.json").read_bytes(),
        )
        out.mkdir(parents=True, exist_ok=True)
        with (out / f"{opt}.json").open("x") as f:
            json.dump(
                {"train": train, "restart": restart, "trials": trials},
                f,
                allow_nan=False,
                separators=(",", ":"),
            )
    for opt in ("adamw", "muon"):
        data = json.loads((out / f"{opt}.json").read_bytes())
        assert data["train"]["opt"] == opt
        assert data["train"]["recipe"]["width"] == args.width
        print(
            opt,
            review(
                **data,
                reference=(
                    reference_dir(args.width, opt) / f"{opt}741.json"
                ).read_bytes(),
            ),
        )


if __name__ == "__main__":
    main()
