"""Replay three archived dense histories with one SiTU packing grid."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from rtx.experimental_dense_inductor import DenseScaleRounding

from . import train_masked_dense as dense
from .report_masked_dense import ROOT

BASE = ROOT / "d512"


def verify(result, seed, width=512, opt="adamw", *, overlap=False):
    original = json.loads((ROOT / f"d{width}" / f"{opt}{seed}.json").read_bytes())
    for key in (
        "opt",
        "device",
        "torch",
        "seed",
        "orders",
        "data",
        "init",
        "recipe",
        "steps",
        "task",
        "validation",
        "repeats",
        "params",
        "start_scores",
        "history",
    ):
        assert result[key] == original[key], (seed, key)
    for a, b in zip(result["rows"], original["rows"], strict=True):
        for k in ("group", "arm", "step", "native", "common"):
            assert a.get(k) == b.get(k), (seed, k, a["step"])
    depth = original["recipe"]["depth"]
    assert result["group_dense_muon"] == (opt == "muon")
    assert result["counts"] == {
        "situ": depth,
        "projections": 2 * depth,
        "bytes": {512: 125841408, 1024: 335560704}[width],
    }
    assert (
        result["screen"] == sha256(plan_bytes(width, opt, overlap=overlap)).hexdigest()
    )


def plan_bytes(width=512, opt="adamw", *, overlap=False):
    base = BASE if width == 512 else ROOT / "refresh" / f"d{width}"
    plan = json.loads((base / "plans.json").read_bytes())
    plan["situ"]["nv"].update(adjoint_path="paired_evict", joint_pack="x4")
    if opt == "muon":
        plan["situ"]["nv"]["gate_path"] = "pairs"
    if overlap:
        assert width == 512
        plan["situ"]["nv"].update(
            adjoint_path="paired_corrected",
            gate_path="pairs",
            down_parallel="dw_first",
            gu_parallel="dw_first",
            down_dw_tile="64x128",
            gu_dw_tile="",
            dw_k128=True,
        )
    return json.dumps(plan, sort_keys=True).encode()


def run(out, width=512, opt="adamw", *, overlap=False):
    out.mkdir(exist_ok=True, parents=True)
    plan = out / "plans.json"
    if plan.exists():
        assert plan.read_bytes() == plan_bytes(width, opt, overlap=overlap)
    else:
        with plan.open("xb") as f:
            f.write(plan_bytes(width, opt, overlap=overlap))
    for seed in (741, 742, 743):
        path = out / f"{opt}{seed}.json"
        if path.exists():
            verify(json.loads(path.read_bytes()), seed, width, opt, overlap=overlap)
            continue
        torch.compiler.reset()
        rewrite = DenseScaleRounding(projection_zero_safe=overlap)
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            result = dense.run(
                opt, seed, plan, 93, None, group_dense_muon=opt == "muon"
            )
        result["counts"] = dict(rewrite.counts)
        verify(result, seed, width, opt, overlap=overlap)
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False)
        print("verified", seed, result["ratios"], flush=True)
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--muon-width", type=int, choices=(512, 1024))
    p.add_argument("--overlap", action="store_true")
    a = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    dense.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(
            a.out,
            a.muon_width or 512,
            "muon" if a.muon_width else "adamw",
            overlap=a.overlap,
        )
