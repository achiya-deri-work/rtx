"""Cold and fresh-process timing for published H128 preparation search."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.autotune.situ_published import tune_published_situ_preparation
from rtx.experimental_situ_moe import SiTUExpertSchedule

from .compare_situ_gate_pack import plans
from .compare_situ_publish import inputs, summaries


def case(idx):
    shape, base, _ = plans(idx)
    if idx in (3, 6):
        root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/published_grid"
        row = json.loads((root / f"reg{shape[0]}0.json").read_text())
        assert list(shape) == row["shape"]
        base = SiTUExpertSchedule(**row["nv"])
    return shape, base


def tune(idx, root, reload):
    shape, base = case(idx)
    (x, g, w, v), ids, inv, _ = inputs(shape)
    peaks = summaries((g, w))
    folder = root / str(idx)
    path = folder / "observations.jsonl"
    before = path.read_bytes() if reload else None
    rng = torch.cuda.get_rng_state()
    start = time.perf_counter()
    result = tune_published_situ_preparation(
        x, g, w, (ids, v, inv), peaks, schedule=base, output_dir=folder, progress=print
    )
    elapsed = time.perf_counter() - start
    assert torch.equal(rng, torch.cuda.get_rng_state())
    assert (result.session_id == "cache") == reload
    if reload:
        assert path.read_bytes() == before
    trials = [json.loads(t) for t in path.read_text().splitlines()]
    assert len(trials) == 10
    assert all(t["outcome"]["status"] == "ok" for t in trials), [
        t["outcome"].get("error", "")[:320] for t in trials
    ]
    print("SELECT", idx, shape, result.config, elapsed, flush=True)
    return {
        "index": idx,
        "shape": shape,
        "schedule": asdict(base),
        "selected": asdict(result.config),
        "seconds": elapsed,
        "trials": [] if reload else trials,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=a.reload)
    dest = a.root / ("reload.json" if a.reload else "search.json")
    doc = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "rows": [],
    }
    for idx in a.indices:
        doc["rows"].append(tune(idx, a.root, a.reload))
        dest.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
