"""Screen paired dense SiTU derivative schedules with fixed rounding and inputs."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx import experimental_situ_eden as eden
from rtx.autotune.situ_eden import tune_situ_eden
from rtx.kernels import situ_eden_adjoint as adj

from . import compare_situ_mx as pair
from .compare_situ_published_model import settings
from .probe_situ_derivative_math import Derivative
from .probe_situ_early_x import screen
from .report_masked_dense import ROOT


@contextmanager
def variant(name):
    if name == "prior":
        yield
        return
    rows, stream, unroll, pairs, bf, panel = map(int, name.split("_"))
    original = eden._run_product
    calls = []

    def product(*args, **kw):
        if panel and args[6] == "adjoint_paired_wide":
            args = (*args[:6], "adjoint_paired_panel", *args[7:])
        return original(*args, **kw)

    def factory(side, width, **kw):
        assert (side, width, kw["capacity"], kw["rotation_size"]) == (
            "paired",
            32,
            8192,
            16,
        )
        assert kw["wide_loads"] and not kw["reuse_gate"] and not kw["route_dot"]
        calls.append(side)
        kw.update(threads=8 * rows, stream_reads=bool(stream))
        return Derivative(
            side, rows, **kw, unroll_dw=bool(unroll), ptx_pairs=bool(pairs), bf=bool(bf)
        )

    with (
        patch.object(eden, "_run_product", product),
        patch.object(eden, "_hidden_panel_rows", lambda *args: panel),
        patch.object(adj, "Derivative", factory),
        patch.object(adj, "CorrectedDerivative", factory),
    ):
        yield
    assert calls, name


def capture(fn, args, dy):
    stream = torch.cuda.current_stream()
    for _ in range(2):
        torch.autograd.grad(fn(*args), args, dy)
    f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(f, stream=stream):
        y = fn(*args)
    with torch.cuda.graph(b, stream=stream):
        grads = torch.autograd.grad(y, args, dy)
    return f, b, y, grads


@torch.no_grad()
def check(graphs, args, dy, seed):
    torch.manual_seed(seed)
    for a, std in zip(args, (1, 0.02, 0.02), strict=True):
        a.normal_(std=std)
    dy.normal_(std=0.01)
    if seed == 614:
        dy[::5].zero_()
        args[0][::7].zero_()
    diff = {}
    for key, (f, b, y, grads) in graphs.items():
        torch.manual_seed(seed)
        f.replay()
        b.replay()
        got = (y, *grads)
        if key == "prior":
            ref = got
            state = torch.cuda.get_rng_state()
            assert all(torch.isfinite(v).all() for v in ref)
        else:
            assert torch.equal(torch.cuda.get_rng_state(), state)
            counts = [
                (v.view(torch.uint8) != r.view(torch.uint8)).sum().item()
                for v, r in zip(got, ref, strict=True)
            ]
            if any(counts):
                diff[key] = counts
    return diff


def tune(d, folder):
    if folder.exists():
        raise FileExistsError(folder)
    args, _, _, _ = pair.inputs((8192, d, d * 5 // 2))
    state = torch.cuda.get_rng_state()

    def search():
        return tune_situ_eden(
            *args,
            output_dir=folder,
            batch_draws=True,
            rotation_size=16,
            max_trials=32,
            time_budget_s=240,
            reuse_cached=True,
            allow_split_k=True,
        )

    cold = search()
    hot = search()
    assert hot.evaluated_trials == 0 and cold.config == hot.config
    assert torch.equal(state, torch.cuda.get_rng_state())
    rows = [
        json.loads(line)
        for line in (folder / "observations.jsonl").read_text().splitlines()
    ]
    print(
        "winner",
        cold.config.adjoint_path,
        "evict trials",
        sum(r["config"]["adjoint_path"] == "paired_evict" for r in rows),
    )
    return {
        "width": d,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "winner": asdict(cold.config),
        "trials": cold.evaluated_trials,
        "hot_trials": hot.evaluated_trials,
        "observations": [
            {
                "plan": r["config"],
                "status": r["outcome"]["status"],
                "ms": r["outcome"].get("median_ms"),
            }
            for r in rows
        ],
    }


def run(d):
    folder = ROOT / ("d512" if d == 512 else "refresh/d1024")
    plan = json.loads((folder / "plans.json").read_bytes())["situ"]["nv"]
    shape = (8192, d, d * 5 // 2)
    args, _, _, dy = pair.inputs(shape)
    ref = pair.oracle(args, None, None, dy)
    op, _ = pair.candidate("dense", "nv", plan, 0, None, None, rotation_size=16)
    fn = torch.compile(
        op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    names = [
        "prior",
        *(
            f"{r}_{s}_{u}_{p}_{bf}_0"
            for r in (16, 32)
            for s, u, p, bf in (
                (0, 1, 0, 0),
                (1, 1, 0, 0),
                (0, 0, 0, 0),
                (0, 1, 1, 0),
                (0, 1, 0, 1),
            )
        ),
        "32_0_1_0_0_4096",
        "32_0_1_0_0_2048",
    ]
    graphs = {}
    oracle = {}
    for key in names:
        with variant(key):
            graphs[key] = capture(fn, args, dy)
        torch.manual_seed(610)
        times, oracle[key] = pair.screen(graphs[key], ref)
        print(key, times, flush=True)
    errors = {seed: check(graphs, args, dy, seed) for seed in (614, 613, 612)}
    valid = {
        k: g for k, g in graphs.items() if not any(k in e for e in errors.values())
    }
    print("equivalent", list(valid), flush=True)
    times = screen(valid)
    winner = min(
        (k for k in valid if k != "prior"), key=lambda k: median(times[k]), default=None
    )
    result = {
        "shape": shape,
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "plan": plan,
        "oracle": oracle,
        "differing_bytes": errors,
        "screen_us": times,
        "winner": winner,
    }
    if winner:
        labels = ("mx", "nv") if d == 1024 else ("nv", "mx")
        m = pair.measure({"mx": graphs["prior"], "nv": graphs[winner]}, labels, 16)
        ratios, gain = pair.speed(m["groups"])
        result.update(comparison=m, ratios=ratios, gain=gain)
        print("prior / candidate", winner, gain, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("d", type=int, choices=(512, 1024))
    p.add_argument("out", type=Path)
    p.add_argument("--tune", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output path")
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = tune(a.d, a.out.with_suffix(".cache")) if a.tune else run(a.d)
    with a.out.open("x") as out:
        print(json.dumps(result, allow_nan=False, indent=1), file=out)
