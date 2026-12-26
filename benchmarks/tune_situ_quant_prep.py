"""Search fresh weight and token preparation around measured H128 training plans."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from rtx.autotune.situ_experts import _prep_neighbors, tune_situ_experts
from rtx.experimental_situ_moe import _JOINT_BANKS, _PARALLEL_BANKS

from .compare_situ_pair_peak import case, job


def tune(idx, root, reload, *, full=False):
    shape, plan, _ = case(idx)
    (x, g, w, weights), ids, inv, _ = job.pair.inputs(shape)
    folder = root / str(idx)
    records = folder / "observations.jsonl"
    before = records.read_bytes() if reload else None
    state = torch.cuda.get_rng_state()
    start = perf_counter()
    plans = _prep_neighbors(plan)
    budget = 16 if full else len(plans)
    result = tune_situ_experts(
        x,
        g,
        w,
        (ids, weights, inv),
        route_gradient="hidden",
        rotation_size=16,
        square_weights=True,
        output_dir=folder,
        max_trials=budget,
        time_budget_s=180,
        preparation_base=None if full else plan,
        progress=print,
    )
    elapsed = perf_counter() - start
    assert torch.equal(state, torch.cuda.get_rng_state())
    assert (result.session_id == "cache") == reload
    if reload:
        assert records.read_bytes() == before
    trials = [json.loads(line) for line in records.read_text().splitlines()]
    assert all(t["outcome"]["status"] == "ok" for t in trials), [
        t["outcome"].get("error", "")[:400]
        for t in trials
        if t["outcome"]["status"] != "ok"
    ]
    assert len(trials) == budget, (len(trials), budget)
    assert set(_JOINT_BANKS + _PARALLEL_BANKS) <= {
        t["config"]["overlap_scan"] for t in trials
    }
    if not full:
        assert result.config in plans
    print("SELECT", idx, shape, result.config.overlap_scan, elapsed, flush=True)
    return {
        "shape": shape,
        "index": idx,
        "seconds": elapsed,
        "selected": asdict(result.config),
        "base": asdict(plan),
        "trials": trials if not reload else [],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--reload", action="store_true")
    p.add_argument(
        "--full", action="store_true", help="Exercise the normal 16-trial search"
    )
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=a.reload)
    dest = a.root / ("reload.json" if a.reload else "search.json")
    doc = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "rows": [],
    }
    for idx in a.indices:
        doc["rows"].append(tune(idx, a.root, a.reload, full=a.full))
        dest.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
