"""Qualify panel candidates in actual reduced-budget searches and fresh processes."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.autotune.situ_eden import tune_situ_eden
from rtx.autotune.situ_experts import tune_situ_experts

from .compare_situ_experts import sample
from .report_situ_hidden_panels import BASE, load


def qualify(root, gpu, routed, reload):
    ref = load(BASE / "dense_muon" / f"update{gpu}.json")
    assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"]
    assert str(torch.__version__) == ref["torch"]
    name = "routed" if routed else "shared"
    folder = root / f"{name}{gpu}"
    if folder.exists() != reload:
        raise ValueError("Use a fresh directory for the first search, then --reload")
    opts = {"rotation_size": 16, "max_trials": 8, "output_dir": folder}
    if routed:
        (x, gu, down, w), ids, inv, _ = sample(*ref["bank"])
        fn = tune_situ_experts
        args = x, gu, down, (ids, w, inv)
        opts.update(square_weights=True, route_gradient="hidden")
        field = "adjoint"
    else:
        torch.manual_seed(711)
        args = tuple(
            (torch.randn(r, c, device="cuda") * std).bfloat16()
            for r, c, std in (
                (ref["tokens"], 768, 1),
                (1024, 768, 0.02),
                (768, 512, 0.02),
            )
        )
        fn = tune_situ_eden
        opts.update(batch_draws=True, reuse_cached=True)
        field = "adjoint_path"
    before = torch.cuda.get_rng_state()
    torch.cuda.synchronize()
    start = time.monotonic()
    result = fn(*args, **opts)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert result.evaluated_trials == (0 if reload else 8)
    rows = [
        json.loads(s) for s in (folder / "observations.jsonl").read_text().splitlines()
    ]
    assert all(r["outcome"]["status"] == "ok" for r in rows)
    assert any(r["config"][field] == "paired_panel" for r in rows)
    if routed:
        plans = [r["config"] for r in rows]
        panels = [p for p in plans if p[field] == "paired_panel"]
        assert len(panels) == 1 + gpu
        for plan in panels:
            assert dict(plan, adjoint="paired_stream") in plans
    data = {
        "device": ref["device"],
        "tokens": ref["tokens"],
        "seconds": seconds,
        "trials": result.evaluated_trials,
        "winner": asdict(result.config),
        "observations": [
            {"plan": r["config"], "ms": r["outcome"]["median_ms"]} for r in rows
        ],
    }
    if reload:
        previous = load(folder / "cold.json")
        assert previous | {"seconds": seconds, "trials": 0} == data
        data.pop("observations")
    with (folder / ("reload.json" if reload else "cold.json")).open("x") as f:
        json.dump(data, f, allow_nan=False)
    print(
        name,
        seconds,
        result.evaluated_trials,
        getattr(result.config, field),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("gpu", type=int, choices=[0, 1])
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--routed-only", action="store_true")
    a = parser.parse_args()
    for routed in [True] if a.routed_only else [True, False]:
        qualify(a.root, a.gpu, routed, a.reload)
