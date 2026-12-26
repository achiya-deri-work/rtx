"""Select and freeze schedules for both dense masked-byte training arms."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch

from rtx.autotune.eden_projection import tune_direct_projection
from rtx.autotune.situ_eden import tune_situ_eden

from . import compare_situ_mx as bench
from .qualify_direct_raster import mx_trials

SHAPES = {512: (1280, 6), 1024: (2560, 8)}
TOKENS = 8192


def search(width, out):
    hidden, _ = SHAPES[width]
    out.mkdir(parents=True)
    record = {
        "width": width,
        "tokens": TOKENS,
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
    }
    args, _, _, dy = bench.inputs((TOKENS, width, hidden))
    reference = bench.oracle(args, None, None, dy)
    plans = []
    for idx in range(3):
        op, plan = bench.candidate("dense", "mx", None, idx, None, None)
        ms, scores = bench.screen(bench.capture(op, args, dy), reference)
        plans.append({"config": plan, "ms": ms, "cosine_rel_l2": scores})
    result = tune_situ_eden(
        *args,
        output_dir=out / "situ",
        batch_draws=True,
        rotation_size=16,
        allow_split_k=True,
    )
    nv = asdict(result.config)
    op, _ = bench.candidate("dense", "nv", nv, 0, None, None, rotation_size=16)
    ms, scores = bench.screen(bench.capture(op, args, dy), reference)
    record["situ"] = {
        "mx": min(plans, key=lambda r: r["ms"][2])["config"],
        "mx_trials": plans,
        "nv": nv,
        "nv_ms": ms,
        "nv_cosine_rel_l2": scores,
        "nv_trials": result.evaluated_trials,
    }
    print("situ", width, plans, ms, nv, flush=True)
    x = args[0]
    for role, n in (("qkv", 3 * width), ("out", width)):
        if width == 512:
            path = Path(f"docs/nvfp4_goal/training_tuning/full_n/gpu0-8192-{n}.json")
            old = json.loads(path.read_text())
            assert (old["d"], old["m"], old["n"], old["torch"]) == (
                width,
                TOKENS,
                n,
                record["torch"],
            )
            record[role] = {"mx": old["mx"], "nv": old["nv"], "source": str(path)}
        else:
            w = (
                (torch.randn(n, width, device="cuda") * 0.02)
                .bfloat16()
                .requires_grad_()
            )
            mx = mx_trials(x, w)
            result = tune_direct_projection(
                x, w, output_dir=out / role, max_trials=len(mx)
            )
            record[role] = {
                "mx": min(mx, key=lambda r: median(r["ms"]))["config"],
                "mx_trials": mx,
                "nv": asdict(result.config),
                "nv_trials": result.evaluated_trials,
            }
        print(role, record[role]["mx"], record[role]["nv"], flush=True)
    for name in ("situ", "qkv", "out"):
        if "source" not in record[name]:
            obs = (out / name / "observations.jsonl").read_text().splitlines()
            record[name]["observations"] = [
                {k: r[k] for k in ("config", "outcome")} for r in map(json.loads, obs)
            ]
    (out / "plans.json").write_text(
        json.dumps(record, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=SHAPES)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        search(a.width, a.output)
