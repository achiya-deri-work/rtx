"""Validate expert direction replays and summarize cosine by layer and projection."""

import argparse
from collections import defaultdict
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from benchmarks.archive_sources import same_sources

from . import probe_situ_muon_alignment as probe
from . import report_situ_muon_exact as reference
from .report_nvfp4_tail import write

exact, load = probe.exact, reference.load
NAMES = ("gate", "up", "down")
PATHS = ("nv", "mx", "fp")


def verify(d, tokens, verify_data=False):
    assert d["tokens"] == tokens and d["seed"] == probe.SEED
    idx = 5 if tokens == 4096 else 0
    assert same_sources(
        d["sources"],
        probe.sources(idx),
        "26e721fde402616d83afa846825f2970e2ecb8b94153e605be550006d961904e",
        "33c7618a645559acec36970839c5602dbe3da0defbce5557e7492da468ce8ff6",
    )
    base = exact.parent.ROOT / str(tokens)
    folder = exact.ROOT / str(tokens)
    setup = load(folder / "setup.json")
    name = f"{probe.SEED}.json"
    control = load(base / name)
    ref = load(folder / name)
    reference.setup(setup, load(base / "setup.json"), control, tokens)
    list(reference.scores(tokens, probe.SEED, ref, control, verify_data))
    assert d["hashes"] == ref["hashes"]
    assert all(d[k] == setup[k] for k in ("torch", "device"))
    assert d["replay"] == ref["selected"]
    assert tuple(d["fields"]) == probe.FIELDS
    keys = set(product(exact.study.STEPS, range(probe.adam.DEPTH), NAMES, PATHS))
    clips = {}
    for step, layer, name, path, clip, rows in d["records"]:
        key = step, layer, name, path
        assert key in keys
        keys.remove(key)
        assert (
            len(rows) == 32
            and 0 < clip <= 1
            and clips.setdefault((step, layer, path), clip) == clip
        )
        if path == "nv":
            norm = ref["selected"]["history"][step - 1][layer + 3]
            assert isclose(clip, min(1.0, 1 / (norm + 1e-6)), rel_tol=1e-6)
        for row in rows:
            assert len(row) == len(probe.FIELDS) and all(isfinite(v) for v in row)
            assert all(abs(v) <= 1.00001 for v in row[:-1]) and row[-1] > 0
            if path == "fp":
                assert all(abs(v - 1) < 1e-5 for v in (*row[:5], row[-1]))
    assert not keys


def summarize(d):
    groups = defaultdict(list)
    for step, layer, name, path, clip, rows in d["records"]:
        for block, mat in ((layer, name), ("all", name), ("all", "all")):
            groups[step, block, mat, path].extend([clip, *row] for row in rows)
    for (step, block, mat, path), rows in groups.items():
        means = map(mean, zip(*rows, strict=True))
        yield {
            "tokens": d["tokens"],
            "step": step,
            "layer": block,
            "projection": mat,
            "path": path,
            "matrices": len(rows),
            **dict(zip(("clip", *probe.FIELDS), means, strict=True)),
        }


def report(root, verify_data=False):
    rows = []
    for tokens in reference.cross.audit.POOLS:
        d = load(root / f"alignment{tokens}.json")
        verify(d, tokens, verify_data)
        rows.extend(summarize(d))
    write(root / "summary.csv", rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=probe.ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for r in report(args.root, args.verify_data):
        if r["layer"] == r["projection"] == "all":
            print(
                r["tokens"],
                r["step"],
                r["path"],
                *(round(r[f], 5) for f in probe.FIELDS),
            )
