"""Inference setup, replay and training-recipe equivalence for Eden layers."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

import rtx
from rtx.experimental_eden_layers import EdenProjection, EdenSiTU
from rtx.models.decoder import situ_glu

from .compare_situ_inference import measure
from .profile_inference_session import elapsed
from .qualify_inference_reuse import linear, stats


def paired(a, b):
    timing = measure({"A": a, "B": b}, 64)
    timing["us"] = {
        k: stats([v * 1000 for g in timing["groups"] for v in g[k]]) for k in "AB"
    }
    return timing


def record(model, x, changed, ref):
    y, first = elapsed(lambda: model(x))
    z, second = elapsed(lambda: model(changed))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = model(x)
    before = x.clone()
    for v, expected in ((changed, z), (before, y)):
        x.copy_(v)
        graph.replay()
        if not result.equal(expected):
            raise ValueError("Replay did not match eager")
    if y.equal(z) or not torch.isfinite(z).all():
        raise ValueError("Invalid changed input result")
    err = float((y.float() - ref).norm() / ref.norm())
    if not 0 <= err < 0.35:
        raise ValueError(f"Invalid FP32 relative L2 {err}")
    return (graph, result), {
        "first_s": first,
        "second_s": second,
        "bytes": sum(t.nbytes for t in (*model.parameters(), *model.buffers())),
        "relative_l2": err,
    }


def compare(kind, m, policy, cache):
    torch.manual_seed(711)
    d = 768
    x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
    changed = torch.randn_like(x)
    dense = kind == "situ"
    n = {"o": d, "qkv": 3 * d, "situ": 1280}[kind]
    raw = linear(d, 2 * n if dense else n)
    raw.weight.normal_(std=0.02)
    ref = x.float() @ raw.weight.float().T
    if dense:
        down = linear(n, d)
        down.weight.normal_(std=0.02)
        src = EdenSiTU(raw.weight, down.weight)
        ref = situ_glu(*ref.chunk(2, -1)) @ down.weight.float().T
    else:
        src = EdenProjection(raw.weight)
    row = {"kind": kind, "m": m, "d": d, "n_or_h": n, "stats": {}}
    with rtx.inference(policy=policy, cache_dir=cache) as session:
        frozen, row["pack_s"] = elapsed(lambda: session.prepare(src))
        frames = {}
        for key, model in (("dynamic", src), ("frozen", frozen)):
            frames[key], row["stats"][key] = record(model, x, changed, ref)
        row["plan"] = asdict(frozen._plans[x.device, m])
        for input_ in (x, changed):
            if not src(input_).equal(frozen(input_)):
                raise ValueError("Packed and training forwards differ")
        if not dense:
            mx, row["mx_pack_s"] = elapsed(
                lambda: session.prepare(raw, config=rtx.MXFP8WeightOnlyConfig())
            )
            frames["mx"], row["stats"]["mx"] = record(mx, x, changed, ref)
        for name in ("dynamic", "mx"):
            if name not in frames:
                continue
            pair = paired(frames[name][0], frames["frozen"][0])
            row[name + "_vs_frozen"] = pair
            print(kind, m, name, "vs frozen", pair["us"], pair["speedup"], flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[128, 512, 4096])
    p.add_argument(
        "--extensive",
        action="store_true",
        help="Use the full inference tuning budget on all arms",
    )
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.cache.mkdir(parents=True, exist_ok=False)
    policy = (
        rtx.AutotunePolicy.preset("extensive")
        if a.extensive
        else rtx.AutotunePolicy.preset("extensive", max_trials=4, max_seconds=60)
    )
    doc = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "policy": asdict(policy),
        "B": "frozen_nvfp4",
        "A": "dynamic_nvfp4 or packed_mxfp8",
        "replays": 64,
        "rows": [],
    }
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for m in a.rows:
            for kind in ("qkv", "o", "situ"):
                doc["rows"].append(compare(kind, m, policy, a.cache))
                a.output.write_text(json.dumps(doc, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
