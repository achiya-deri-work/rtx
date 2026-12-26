"""Verify the eight-trial dynamic H128 training search and fresh-process reload."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.autotune.situ_experts import tune_situ_experts

from .compare_situ_experts import sample
from .report_situ_h128_dx import ROOT, load


def main(e, cache, reload, tall=False):
    ref = load(
        ROOT / ("banks/scale/profile/fused.json" if tall else f"hdxcast{e}.json")
    )
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    (x, gu, w, weights), ids, inv, _ = sample(*ref["bank"])
    before = torch.cuda.get_rng_state()
    records = cache / "observations.jsonl"
    length = records.stat().st_size if reload else 0
    result = tune_situ_experts(
        x,
        gu,
        w,
        (ids, weights, inv),
        route_gradient="hidden",
        rotation_size=16,
        square_weights=True,
        output_dir=cache,
        max_trials=8,
    )
    assert torch.equal(before, torch.cuda.get_rng_state())
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    assert len(rows) == 8
    assert all(r["outcome"]["status"] == "ok" for r in rows)
    assert (result.session_id == "cache") == reload
    if reload:
        assert records.stat().st_size == length
        assert load(cache / "selected.json") == asdict(result.config)
    else:
        with (cache / "selected.json").open("x") as f:
            json.dump(asdict(result.config), f, allow_nan=False)
            f.write("\n")
    panels = [r for r in rows if r["config"]["adjoint"] == "paired_panel"]
    assert len(panels) == (2 - int(tall) if e == 128 else 0)
    for plan in panels:
        control = dict(plan["config"], adjoint="paired_stream")
        assert any(r["config"] == control for r in rows)
    rows = [r for r in rows if r not in panels]
    narrow = [r for r in rows if r["config"].get("half_panel")]
    assert len(narrow) == int(e == 64 or tall)
    stripes = [
        r
        for r in rows
        if r["config"]["dy_tile"] == "64x64x128_stripe64"
        and not r["config"].get("half_panel")
    ]
    assert len(stripes) == 1
    other = dict(stripes[0]["config"], dy_tile="64x64x256")
    assert any(r["config"] == other for r in rows)
    print(result.session_id, result.config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experts", type=int, choices=(64, 128))
    p.add_argument("cache", type=Path)
    p.add_argument("--reload", action="store_true")
    p.add_argument("--tall", action="store_true")
    args = p.parse_args()
    if not args.reload and args.cache.exists():
        p.error("Use a fresh cache")
    if args.tall and args.experts != 128:
        p.error("Only E128 uses the 64K control")
    main(args.experts, args.cache, args.reload, args.tall)
