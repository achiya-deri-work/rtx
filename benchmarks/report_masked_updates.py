"""Recompute masked-byte full-step comparisons from individual, ordered blocks."""

import json
from hashlib import sha256
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import median

from .report_e32_masked import OPTS, write
from .report_e32_stack import ORDERS, distribution, ratio
from .report_masked_e128 import ROOT
from .report_masked_stabilization import CONTROL


def read(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest
    return json.loads(raw)


def summarize(d, board, keys):
    checks = d["checks"]
    assert [r["step"] for r in checks] == [12, 140, 268, 396, 524]
    assert set(d["history"]) == set(d["setup"]) == set(keys)
    assert [r["group"] for r in d["rows"]] == [
        i for i in range(4) for _ in range(4 * len(keys))
    ]
    for v in checks:
        assert set(v["scores"]) == set(keys)
        for loss, acc in v["scores"].values():
            assert isfinite(loss) and loss > 0 and 0 <= acc <= 1
    stats, comparisons = [], []
    for name in keys:
        assert len(d["history"][name]) == 524
        for loss, acc, norm in d["history"][name]:
            assert all(map(isfinite, (loss, acc, norm))) and 0 <= acc <= 1 and norm >= 0
        rows = [r for r in d["rows"] if r["key"] == name]
        assert [r["step"] for r in rows] == list(range(44, 525, 32))
        assert [r["group"] for r in rows] == [i // 4 for i in range(16)]
        assert all(len(r["phase_ms"]) == 3 for r in rows)
        t = {"optimizer": OPTS[board], "arm": name, **d["setup"][name]}
        for metric in ("gpu_ms", "wall_ms"):
            t.update(distribution([r[metric] for r in rows], metric))
        for i, phase in enumerate(("forward", "backward", "update")):
            t.update(distribution([r["phase_ms"][i] for r in rows], phase))
        t["loss"], t["accuracy"] = checks[-1]["scores"][name]
        stats.append(t)
    for a, b in combinations(keys, 2):
        groups = []
        for i, order in enumerate(ORDERS):
            rows = [r for r in d["rows"] if r["key"] in (a, b) and r["group"] == i]
            assert "".join("AB"[(r["key"] == b) ^ bool(board)] for r in rows) == order
            av, bv = [
                median(r["wall_ms"] for r in rows if r["key"] == k) for k in (a, b)
            ]
            groups.append(av / bv)
        speed = ratio(groups)
        assert d["pairs"][a + "_to_" + b] == {"groups": groups, "speed": speed}
        av, bv = [
            next(t["wall_ms_p50"] for t in stats if t["arm"] == k) for k in (a, b)
        ]
        comparisons.append(
            {
                "optimizer": OPTS[board],
                "baseline": a,
                "candidate": b,
                "paired": speed,
                "pooled": av / bv,
                **{f"group{i}": v for i, v in enumerate(groups)},
            }
        )
    return stats, comparisons


def validate(d, board, config):
    opt = OPTS[board]
    if config == "packing":
        ref = read(ROOT / f"{opt}741.json", d["archive"])
        assert all(
            d[k] == ref[k]
            for k in ("device", "torch", "opt", "seed", "init", "validation", "screen")
        )
        assert ref["task"] == dict(d["task"], train_bytes=ref["task"]["train_bytes"])
        assert d["history"]["mx"] == ref["history"]["A"][:524]
        assert d["history"]["packed"] == ref["history"]["B"][:524]
        assert d["counts"]["routed"] == d["counts"]["shared"] == 8
        return summarize(d, board, ("mx", "fresh", "packed"))

    meta = d["ref"]
    ref = read(CONTROL / f"mlm741{opt}{board}.json", meta["log_sha256"])
    assert all(ref[k] == v for k, v in meta.items() if k != "log_sha256")
    assert (
        d["chosen"]
        == read(CONTROL.parent / "jointdw1.json", d["screen"])["plans"]["nv"]
    )
    assert d["steps"] == 524 and d["grouped"] == bool(board)
    tokens = int(config)
    assert d.get("tokens", 8192) == tokens
    keys = ("mx_fast", "nv_fast")
    if tokens == 8192:
        keys = ("mx", "nv", *keys)
        for k in keys:
            precision = "mx" if k.startswith("mx") else "publish"
            assert d["history"][k] == ref["history"][precision][:524]
        for r in d["checks"]:
            for k in ("mx", "nv"):
                assert r["scores"][k] == r["scores"][k + "_fast"]
    else:
        assert d["preparation"] == dict(ref["preparation"], peak_warps=0)
        assert d["task"]["targets_per_step"] == 77 * tokens // 512
        assert d["task"]["validation_targets"] == 16 * 77 * tokens // 512
    assert d["counts"] == {
        k: dict(ref["counts"]["publish"], bytes=1152 * 6 * tokens)
        for k in keys
        if k.startswith("nv")
    }
    return summarize(d, board, keys)


def verify_corpus(d, tokens):
    """Check inputs and validation against the fixed-seed TinyStories shard."""
    import numpy as np

    from .e32_masked import corrupt

    path = Path("training_data/tinystories-train-00000.byte_tokens.npy")
    raw = np.load(path, mmap_mode="r")
    assert len(raw) >= 540 * tokens
    for name, block, seed in (
        ("data", raw[: 524 * tokens], 8741),
        ("validation", raw[-16 * tokens :], 19873),
    ):
        source = "train_bytes" if name == "data" else "validation_bytes"
        assert sha256(block).hexdigest() == d["task"][source]
        assert (
            sha256(corrupt(block.reshape(-1, tokens // 512, 512), seed)).hexdigest()
            == d[name]
        )


def report(root, config):
    stats, pairs = [], []
    inputs = []
    prefix = "packing" if config == "packing" else "fast"
    for i in range(2):
        d = json.loads((root / f"{prefix}{i}.json").read_bytes())
        x, y = validate(d, i, config)
        stats.extend(x)
        pairs.extend(y)
        meta = d if "data" in d else d["ref"]
        inputs.append((meta["data"], meta["validation"], d.get("ref", d)["init"]))
    assert inputs[0] == inputs[1]
    if (
        config != "8192"
        and Path("training_data/tinystories-train-00000.byte_tokens.npy").exists()
    ):
        verify_corpus(d, 32768 if config == "packing" else int(config))
    write(root / "latency.csv", stats)
    write(root / "pairs.csv", pairs)


if __name__ == "__main__":
    report(ROOT / "packing", "packing")
    report(CONTROL.parent / "stack", "8192")
    for config in ("16384", "32768"):
        report(CONTROL.parent / "stack" / config, config)
